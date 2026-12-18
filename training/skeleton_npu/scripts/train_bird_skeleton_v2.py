#!/usr/bin/env python3
"""
train_bird_skeleton_v2.py -- Bird 0x20 v2: ConvNeXt-FPN teacher (CUB + NABirds) -> COCO
wild-bird pseudo labels -> 5-branch ACB-RepVGG student (KD + EMA + 2 mining rounds) ->
fold -> INT16 range alignment -> QAT -> export.

Smoke:  python train_bird_skeleton_v2.py --smoke --steps 2
Full:   python train_bird_skeleton_v2.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
sys.dont_write_bytecode = True

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
import time                                                      # noqa: E402
from collections import defaultdict                              # noqa: E402
from functools import partial                                    # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple    # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import repvgg_kd as R                                            # noqa: E402
from train_bird_skeleton import CUBBirdDataset                   # noqa: E402
from train_people_skeleton_v2 import (                           # noqa: E402
    NegImageDataset, _even_subset, _fast_to_np2k_input, _load_rgb,
)
from yuv420_augment import (                                     # noqa: E402
    augment_sample, bark_strip_occlusion, random_horizontal_flip, random_scale_crop_shift,
)

VARIANT = "bird_0x20"
BIRD_CAT = 16
N_KP = 7
CLS_WEIGHTS = (1.35, 1.35, 1.25, 1.15, 1.45, 1.45, 1.40, 1.30)
V1_NEG_LIMIT = 2000          # v1 trained on the first 2000 sorted bird_negatives
NABIRDS_DIR = C.WORKSPACE / "datasets" / "nabirds"
NABIRDS_PART_NAMES = ("left eye", "right eye", "bill", "crown",
                      "left wing", "right wing", "tail")         # canonical class order
Item = Tuple[Path, np.ndarray, np.ndarray, np.ndarray]           # path, kps, vis, boxes


# --------------------------------------------------------------------------
# data indices / splits (shared with eval_bird_v2_qdata.py)
# --------------------------------------------------------------------------
def load_coco_bird_index(split: str) -> Tuple[List[Path], List[Dict[str, Any]]]:
    """Return ``(non_bird_image_paths, bird_image_records)`` for a COCO split."""
    img_dir = C.COCO_DIR / "images" / f"{split}2017"
    with open(C.COCO_DIR / "annotations" / f"instances_{split}2017.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    birds: Dict[int, List[dict]] = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] == BIRD_CAT:
            birds[a["image_id"]].append(a)
    existing = set(os.listdir(img_dir))
    non_bird: List[Path] = []
    records: List[Dict[str, Any]] = []
    for im in sorted(data["images"], key=lambda x: x["id"]):
        if im["file_name"] not in existing:
            continue
        anns = birds.get(im["id"])
        if not anns:
            non_bird.append(img_dir / im["file_name"])
            continue
        if any(a.get("iscrowd", 0) for a in anns):
            continue                      # unlabelled flock members would train as background
        boxes = [[float(v) for v in a["bbox"]] for a in anns
                 if a["bbox"][2] >= 16 and a["bbox"][3] >= 16]
        if boxes:
            records.append({"file_name": im["file_name"], "path": str(img_dir / im["file_name"]),
                            "width": int(im["width"]), "height": int(im["height"]),
                            "boxes": boxes})
    return non_bird, records


def _rows(path: Path) -> List[List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]


def load_nabirds(root: Path = NABIRDS_DIR) -> Optional[Tuple[List[Item], List[Item]]]:
    """``(train_items, test_items)`` with >= 3 canonical keypoints, or None if absent."""
    if (root / "nabirds" / "images.txt").exists():
        root = root / "nabirds"
    if not (root / "images.txt").exists():
        return None
    name_to_id = {" ".join(r[1:]).lower(): r[0] for r in _rows(root / "parts" / "parts.txt")}
    missing = [n for n in NABIRDS_PART_NAMES if n not in name_to_id]
    if missing:
        raise RuntimeError(f"NABirds parts.txt lacks {missing}; found {sorted(name_to_id)}")
    part_to_cls = {name_to_id[n]: j for j, n in enumerate(NABIRDS_PART_NAMES)}
    kps: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros((1, N_KP, 2)))
    vis: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros((1, N_KP)))
    for img_id, part_id, x, y, v in _rows(root / "parts" / "part_locs.txt"):
        j = part_to_cls.get(part_id)
        if j is not None and int(v) > 0:
            kps[img_id][0, j] = (float(x), float(y))
            vis[img_id][0, j] = 1.0
    boxes = {r[0]: np.array([[float(v) for v in r[1:5]]]) for r in _rows(root / "bounding_boxes.txt")}
    split = {r[0]: int(r[1]) for r in _rows(root / "train_test_split.txt")}
    train: List[Item] = []
    test: List[Item] = []
    for row in _rows(root / "images.txt"):
        img_id, rel = row[0], " ".join(row[1:])
        if img_id in vis and img_id in boxes and vis[img_id].sum() >= 3:
            item = (root / "images" / rel, kps[img_id], vis[img_id], boxes[img_id])
            (train if split.get(img_id) == 1 else test).append(item)
    return train, test


def nabirds_eval_split(test: Sequence[Item], n: int, final: bool) -> List[Item]:
    """Disjoint halves of the test split: even = model selection, odd = final eval."""
    return _even_subset(list(test)[1 if final else 0::2], n)


def bird_negative_splits(n_each: int = 200) -> Tuple[List[Path], List[Path], List[Path]]:
    """Deterministic ``(train, selection_val, final_eval)`` split of bird_negatives."""
    paths = C.image_paths(C.NEG_DIR)
    pool = paths[V1_NEG_LIMIT:] if len(paths) >= V1_NEG_LIMIT + 2 * n_each else paths
    held = _even_subset(pool, min(2 * n_each, len(paths) // 5))
    held_set = set(held)
    return [p for p in paths if p not in held_set], held[0::2], held[1::2]


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------
def encode_birds(kps_m: np.ndarray, vis_m: np.ndarray, boxes: np.ndarray, spec,
                 W: int = 384, H: int = 256) -> Dict[str, torch.Tensor]:
    items: List[Tuple[int, float, float, float, float, float]] = []
    for i in range(kps_m.shape[0]):
        bx, by, bw, bh = (float(v) for v in boxes[i])
        scale = math.sqrt(max(bw * bh, 400.0)) / 140.0 if (bw > 4 and bh > 4) else 1.0
        scale = float(np.clip(scale, 0.55, 1.35))
        for j in range(N_KP):
            if vis_m[i, j] > 0.5:
                sz = float(np.clip(C.BIRD_KP_SIZES[j] * scale, 8.0, 64.0))
                items.append((j, float(kps_m[i, j, 0]), float(kps_m[i, j, 1]), sz, sz, 1.0))
        if bw >= 8.0 and bh >= 8.0:
            items.append((7, bx + bw * 0.5, by + bh * 0.5, bw, bh, 1.0))
    t = C.build_box_targets(items, spec, img_w=W, img_h=H)
    t["paf1"] = C.build_paf_multi(kps_m, vis_m, C.BIRD_LIMBS, N_KP, 16, 24, 16.0)
    t["paf2"] = C.build_paf_multi(kps_m, vis_m, C.BIRD_LIMBS, N_KP, 8, 12, 32.0)
    return t


class BirdV2Dataset(torch.utils.data.Dataset):
    """CUB + NABirds + optional pseudo-labelled COCO birds + 25% hard negatives."""

    def __init__(self, items: Sequence[Item], neg_coco: Sequence[Path],
                 neg_bird: Sequence[Path], neg_prob: float = 0.25,
                 size: Tuple[int, int] = (384, 256), seed: int = 0):
        self.items: List[Item] = list(items)
        self.base_pools = [list(p) for p in (neg_coco, neg_bird) if len(p)]
        self.neg_pools = [list(p) for p in self.base_pools]
        self.hard_negs: set = set()
        self.neg_prob = neg_prob if self.neg_pools else 0.0
        self.size = size
        self.seed = seed
        self.spec = C.p2q.VARIANTS[VARIANT]

    def add_hard_negatives(self, paths: Sequence[Path], weight: int = 4) -> None:
        """Accumulate mined paths so each appears ``weight`` times in its source pool."""
        self.hard_negs.update(paths)
        self.neg_pools = [base + [p for p in base if p in self.hard_negs] * (weight - 1)
                          for base in self.base_pools]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key) -> Dict[str, Any]:
        epoch, idx = key if isinstance(key, tuple) else (0, key)
        rng = np.random.default_rng(self.seed * 100003 + epoch * 999983 + idx)
        W, H = self.size
        use_neg = rng.random() < self.neg_prob
        if use_neg:
            pool = self.neg_pools[int(rng.integers(0, len(self.neg_pools)))]
            img = _load_rgb(pool[int(rng.integers(0, len(pool)))])
            kps = np.zeros((0, N_KP, 2))
            vis = np.zeros((0, N_KP))
            boxes = np.zeros((0, 4))
        else:
            path, kps0, vis0, box0 = self.items[idx]
            img = _load_rgb(path)
            kps, vis, boxes = kps0.copy(), vis0.copy(), box0.copy()

        img, kps, vis, boxes, _ = random_scale_crop_shift(
            img, kps, vis, boxes, out_size=(W, H), scale_range=(0.60, 1.35),
            distant_prob=0.0 if use_neg else 0.28, distant_scale=(0.25, 0.65), rng=rng)
        img, kps, vis, boxes, _ = random_horizontal_flip(
            img, kps, vis, boxes, flip_pairs=C.BIRD_FLIP_PAIRS, rng=rng, p=0.5)
        if not use_neg and rng.random() < 0.35:
            protect = (0, 1, 2) if rng.random() < 0.5 else ()
            img, kps, vis, _ = bark_strip_occlusion(
                img, kps, vis, rng=rng, n_strips=1, width_range=(0.06, 0.16), protect=protect)
        img, kps, vis, _ = augment_sample(img, kps, vis, rng=rng, enable_bark=False)

        t = encode_birds(kps, vis, boxes, self.spec, W, H)
        k_eval = np.zeros((N_KP, 2), np.float32)
        v_eval = np.zeros(N_KP, np.float32)
        b_eval = np.zeros(4, np.float32)
        if kps.shape[0]:
            i = int(np.argmax(boxes[:, 2] * boxes[:, 3]))
            k_eval, v_eval, b_eval = (kps[i].astype(np.float32), vis[i].astype(np.float32),
                                      boxes[i].astype(np.float32))
        return {"image": torch.from_numpy(_fast_to_np2k_input(img)), **t,
                "kps": torch.from_numpy(k_eval), "vis": torch.from_numpy(v_eval),
                "body_box": torch.from_numpy(b_eval),
                "is_neg": torch.tensor(float(use_neg), dtype=torch.float32)}


class BirdValDataset(torch.utils.data.Dataset):
    """The v1 CUB test split (same stride sampling)."""

    def __init__(self, max_samples: int = 500):
        self.base = CUBBirdDataset(root=C.CUB_DIR, split="test", augment=False,
                                   max_samples=max_samples)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return self.base[i]


class BirdEvalDataset(torch.utils.data.Dataset):
    """Single-bird items resized to 384x256 the same way as the v1 CUB evaluation."""

    def __init__(self, items: Sequence[Item], size: Tuple[int, int] = (384, 256)):
        self.items = list(items)
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        from PIL import Image
        path, kps, vis, box = self.items[i]
        W, H = self.size
        with Image.open(path) as im:
            ow, oh = im.size
            img = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
        sx, sy = W / ow, H / oh
        return {"image": torch.from_numpy(_fast_to_np2k_input(img)),
                "kps": torch.from_numpy((kps[0] * (sx, sy)).astype(np.float32)),
                "vis": torch.from_numpy(vis[0].astype(np.float32)),
                "body_box": torch.from_numpy((box[0] * (sx, sy, sx, sy)).astype(np.float32))}


# --------------------------------------------------------------------------
# pseudo labels
# --------------------------------------------------------------------------
@torch.no_grad()
def pseudo_label(teacher: torch.nn.Module, records: Sequence[Dict[str, Any]], out_path: Path,
                 device: torch.device, batch_size: int, num_workers: int,
                 conf: float = 0.42) -> List[Item]:
    spec = C.p2q.VARIANTS[VARIANT]
    teacher.eval()
    loader = C.make_loader(NegImageDataset([Path(r["path"]) for r in records]),
                           batch_size=batch_size, shuffle=False, num_workers=num_workers)
    items: List[Item] = []
    dump: List[Dict[str, Any]] = []
    cursor = n_kp = n_birds = 0
    for batch in loader:
        out = teacher(batch["image"].to(device, non_blocking=True))
        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        for b in range(h1.shape[0]):
            rec = records[cursor]
            cursor += 1
            sx, sy = rec["width"] / 384.0, rec["height"] / 256.0
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf, max_per_cls=32)
            boxes = np.asarray(rec["boxes"], dtype=np.float64)
            kps = np.zeros((len(boxes), N_KP, 2))
            vis = np.zeros((len(boxes), N_KP))
            cands = []
            for j in range(N_KP):
                for d_i, det in enumerate(dets[j]):
                    x, y = det[1] * sx, det[2] * sy
                    for i, (bx, by, bw, bh) in enumerate(boxes):
                        if (bx - 0.12 * bw <= x <= bx + 1.12 * bw
                                and by - 0.12 * bh <= y <= by + 1.12 * bh):
                            cands.append((det[0], i, j, d_i, x, y))
            used = set()
            for _, i, j, d_i, x, y in sorted(cands, reverse=True):
                if vis[i, j] == 0 and (j, d_i) not in used:
                    kps[i, j] = (min(max(x, 0.0), rec["width"] - 1),
                                 min(max(y, 0.0), rec["height"] - 1))
                    vis[i, j] = 1.0
                    used.add((j, d_i))
            n_kp += int(vis.sum())
            n_birds += len(boxes)
            items.append((Path(rec["path"]), kps, vis, boxes))
            dump.append({"file_name": rec["file_name"], "boxes": boxes.tolist(),
                         "kps": kps.tolist(), "vis": vis.tolist()})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"conf": conf, "images": dump}), encoding="utf-8")
    print(f"[pseudo] images={len(items)} birds={n_birds} keypoints={n_kp} -> {out_path}", flush=True)
    return items


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
@torch.no_grad()
def _neg_any_fp(model, loader, device, spec, conf_thr: float) -> float:
    n = fp = 0
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        for b in range(h1.shape[0]):
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
            n += 1
            fp += int(any(dets.values()))
    return fp / max(n, 1)


@torch.no_grad()
def _eval_positives(model, loader, device, spec, conf_thr: float) -> Dict[str, Any]:
    hits, seen = np.zeros(N_KP), np.zeros(N_KP)
    eye_hits = eye_total = body_hits = body_total = 0
    eye_errs: List[float] = []
    ious: List[float] = []
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        kps, vis, bb = (batch[k].numpy() for k in ("kps", "vis", "body_box"))
        for b in range(h1.shape[0]):
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf_thr)
            for j in range(N_KP):
                if vis[b, j] > 0.5:
                    seen[j] += 1
                    if any(math.hypot(d[1] - kps[b, j, 0], d[2] - kps[b, j, 1]) < 15.0
                           for d in dets[j][:2]):
                        hits[j] += 1
            eyes = [kps[b, j] for j in (0, 1) if vis[b, j] > 0.5]
            if eyes:
                eye_total += 1
                eye_dets = sorted(dets[0] + dets[1], reverse=True)
                if eye_dets:
                    err = min(math.hypot(eye_dets[0][1] - e[0], eye_dets[0][2] - e[1]) for e in eyes)
                    if err < 15.0:
                        eye_hits += 1
                        eye_errs.append(float(err))
            x, y, w, h = (float(v) for v in bb[b])
            if w > 4 and h > 4:
                body_total += 1
                gt = (x + w * 0.5, y + h * 0.5, w, h)
                iou = max((C.box_iou_cxcywh(d[1:], gt) for d in dets[7][:2]), default=0.0)
                ious.append(iou)
                body_hits += int(iou >= 0.5)
    return {
        "eye_recall_15px": round(eye_hits / max(eye_total, 1), 4),
        "eye_med_px": round(float(np.median(eye_errs)) if eye_errs else 999.0, 2),
        "body_recall_iou50": round(body_hits / max(body_total, 1), 4),
        "body_mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
        "kp_recall_15px": round(float(hits.sum() / max(seen.sum(), 1)), 4),
        "wing_tail_recall": round(float(hits[4:7].sum() / max(seen[4:7].sum(), 1)), 4),
        "per_kp": {C.BIRD_CLASSES[j]: round(float(hits[j] / max(seen[j], 1)), 4)
                   for j in range(N_KP)},
    }


@torch.no_grad()
def evaluate_bird_v2(model: torch.nn.Module, val_loaders: Dict[str, Any], neg_coco_loader,
                     neg_bird_loader, device: torch.device,
                     conf_thr: float = 0.25) -> Dict[str, Any]:
    """Positive terms are averaged over the validation sets (CUB, NABirds)."""
    model.eval()
    spec = C.p2q.VARIANTS[VARIANT]
    res = {name: _eval_positives(model, ld, device, spec, conf_thr)
           for name, ld in val_loaders.items()}
    mean = {k: float(np.mean([r[k] for r in res.values()]))
            for k in ("eye_recall_15px", "body_recall_iou50", "kp_recall_15px", "wing_tail_recall")}
    fp_coco = _neg_any_fp(model, neg_coco_loader, device, spec, conf_thr)
    fp_bird = _neg_any_fp(model, neg_bird_loader, device, spec, conf_thr)
    score = (0.38 * mean["eye_recall_15px"] + 0.25 * mean["body_recall_iou50"]
             + 0.25 * mean["kp_recall_15px"] + 0.12 * mean["wing_tail_recall"]
             - 0.18 * fp_coco - 0.12 * fp_bird)
    flat = {f"{name}_{k}": v for name, r in res.items() for k, v in r.items() if k != "per_kp"}
    return {"score": round(score, 4), **flat, "neg_coco_fp": round(fp_coco, 4),
            "neg_bird_fp": round(fp_bird, 4),
            "per_kp": {name: r["per_kp"] for name, r in res.items()}}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--teacher-epochs", type=int, default=18)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qat-epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--teacher-batch-size", type=int, default=32)
    ap.add_argument("--skip-teacher-if-exists", action="store_true",
                    help="reuse the best teacher checkpoint as-is when present")
    ap.add_argument("--resume-student", nargs="?", const="auto", default=None,
                    help="checkpoint path; no value = this script's student_last.pt")
    ap.add_argument("--epoch-samples", type=int, default=24000, help="0 = full dataset")
    ap.add_argument("--mine-epochs", default="25,45")
    ap.add_argument("--teacher-lr", type=float, default=4e-4)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--qat-lr", type=float, default=1.5e-4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--val-samples", type=int, default=500)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume-teacher", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA")
    torch.backends.cudnn.benchmark = True
    smoke = args.smoke
    bs = 2 if smoke else args.batch_size
    teacher_bs = bs if smoke else args.teacher_batch_size
    nw = 0 if smoke else args.num_workers
    max_steps = args.steps if smoke else None
    epoch_samples = 0 if smoke else args.epoch_samples
    t_epochs = 1 if smoke else args.teacher_epochs
    s_epochs = 2 if smoke else args.epochs
    q_epochs = 1 if smoke else args.qat_epochs
    mine_epochs = [1, 2] if smoke else R.parse_epochs(args.mine_epochs)
    spec = C.p2q.VARIANTS[VARIANT]
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    teacher_path = C.RUN_DIR / ("bird_v2_teacher_smoke.pt" if smoke else "bird_v2_teacher_best.pt")
    rep_path = C.RUN_DIR / ("bird_v2_rep_smoke.pt" if smoke else "bird_v2_rep_best.pt")
    qat_path = C.RUN_DIR / ("bird_v2_qat_smoke.pt" if smoke else "bird_v2_qat_best.pt")
    last_path = C.RUN_DIR / ("bird_v2_student_last_smoke.pt" if smoke
                             else "bird_v2_student_last.pt")
    resume_student = None
    if args.resume_student:
        resume_student = last_path if args.resume_student == "auto" else Path(args.resume_student)
        if not resume_student.is_file():
            raise SystemExit(f"--resume-student: {resume_student} not found")
    teacher_ckpt = Path(args.resume_teacher) if args.resume_teacher else None
    if teacher_ckpt is not None and not teacher_ckpt.is_file():
        raise SystemExit(f"--resume-teacher: {teacher_ckpt} not found")
    if teacher_ckpt is None and args.skip_teacher_if_exists and teacher_path.is_file():
        teacher_ckpt = teacher_path
    out = Path(args.out) if args.out else (
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "bird_skeleton_0x20_v2.bin")
    if out.name == "bird_skeleton_0x20.bin":
        raise SystemExit(f"refusing to write v1 export name: {out}")
    t_start = time.time()

    # ---- data ----
    cub = CUBBirdDataset(root=C.CUB_DIR, split="train", augment=True,
                         max_samples=(6 if smoke else None), neg_limit=0)
    base_items: List[Item] = [
        (C.CUB_DIR / "images" / rel, k.reshape(1, N_KP, 2), v.reshape(1, N_KP), b.reshape(1, 4))
        for rel, k, v, b in cub.items]
    n_cub = len(base_items)
    nab = load_nabirds()
    if nab is None and not smoke:
        raise SystemExit(f"NABirds not found under {NABIRDS_DIR}")
    nab_train, nab_test = nab if nab is not None else ([], [])
    base_items += nab_train[:6] if smoke else nab_train
    neg_coco_train, wild_records = load_coco_bird_index("train")
    neg_coco_val, _ = load_coco_bird_index("val")
    neg_bird_train, neg_bird_val, _ = bird_negative_splits()
    if smoke:
        neg_coco_train, neg_bird_train = neg_coco_train[:32], neg_bird_train[:32]
        wild_records = wild_records[:16]
    print(f"[data] cub={n_cub} nabirds={len(base_items) - n_cub} "
          f"coco_bird_imgs={len(wild_records)} neg_coco={len(neg_coco_train)} "
          f"neg_bird={len(neg_bird_train)}", flush=True)

    val_n = 4 if smoke else args.val_samples
    cub_val = BirdValDataset(max_samples=val_n)
    val_loaders = {"cub": C.make_loader(cub_val, batch_size=bs, shuffle=False)}
    if nab_test:
        nab_val = BirdEvalDataset(nabirds_eval_split(nab_test, val_n, final=False))
        val_loaders["nabirds"] = C.make_loader(nab_val, batch_size=bs, shuffle=False)
    sel_coco = _even_subset(neg_coco_val[0::2], 4 if smoke else 300)
    sel_bird = neg_bird_val[:4] if smoke else neg_bird_val
    neg_coco_loader = C.make_loader(NegImageDataset(sel_coco), batch_size=bs, shuffle=False)
    neg_bird_loader = C.make_loader(NegImageDataset(sel_bird), batch_size=bs, shuffle=False)

    loss_fn = partial(R.compute_loss_v3, n_classes=spec.n_classes, spec=spec, box_cls_id=7,
                      cls_weights=CLS_WEIGHTS, paf_weight=0.5)
    qat_loss_fn = partial(loss_fn, paf_weight=0.3)

    def eval_fn(model):
        return evaluate_bird_v2(model, val_loaders, neg_coco_loader, neg_bird_loader, device)

    def dataset_for(items: Sequence[Item]) -> BirdV2Dataset:
        return BirdV2Dataset(items, neg_coco_train, neg_bird_train, seed=args.seed)

    def loader_for(ds: BirdV2Dataset, batch: int):
        return R.make_epoch_loader(ds, batch, nw, drop_last=not smoke,
                                   epoch_samples=epoch_samples, seed=args.seed)

    # ---- stage 0: teacher ----
    teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small")
    if teacher_ckpt is not None:
        R.load_model_ckpt(teacher, teacher_ckpt)
        teacher.to(device).eval().requires_grad_(False)
        print(f"[teacher] loaded {teacher_ckpt}", flush=True)
    else:
        teacher_loader = loader_for(dataset_for(base_items), teacher_bs)
        R.train_teacher(teacher, teacher_loader, loss_fn, eval_fn, device, epochs=t_epochs,
                        lr=args.teacher_lr, use_amp=args.amp, best_path=teacher_path,
                        eval_every=args.eval_every, max_steps=max_steps, auto_resume=not smoke)
        del teacher_loader

    # ---- stage 1: pseudo labels ----
    pseudo_path = (C.SMOKE_EXPORT_DIR / "coco_bird_pseudo_v2_smoke.json" if smoke
                   else C.WORKSPACE / "datasets" / "coco_bird_pseudo_v2.json")
    wild_items = pseudo_label(teacher, wild_records, pseudo_path, device, teacher_bs, nw)

    # ---- stage 2: RepVGG student ----
    student = R.RepZ8SkeletonNet(VARIANT, use_paf_aux=True, kd_dim=teacher.fpn_dim)
    v1_best = C.RUN_DIR / "bird_best.pt"
    if v1_best.exists():
        student.load_from_z8net(v1_best)
        print(f"[warm-start] {v1_best}", flush=True)
    else:
        base = C.p2q.Z8SkeletonNet(VARIANT, use_paf_aux=True)
        C.init_backbone_from_stock(base, VARIANT)
        student.load_from_z8net_state(base.state_dict())
        print("[warm-start] stock backbone", flush=True)

    train_ds = dataset_for(base_items + wild_items)

    def after_epoch(ep: int, ema: R.ModelEMA):
        if ep not in mine_epochs:
            return None
        rng = np.random.default_rng(args.seed + ep)
        max_scan = 16 if smoke else 6000
        # tree/background negatives get up to half of the scan budget
        pools = []
        for pool, budget in zip((neg_bird_train, neg_coco_train), (max_scan // 2, None)):
            n = min(len(pool), budget if budget is not None else max_scan - len(pools))
            pools += [pool[int(i)] for i in rng.choice(len(pool), size=n, replace=False)]
        hard, quantiles = R.mine_hard_negatives(
            ema.module, pools, device, max_scan=max_scan, top_k=8 if smoke else 1000,
            batch_size=bs, num_workers=nw, seed=args.seed + ep)
        train_ds.add_hard_negatives(hard, weight=4)
        name = "bird_v2_hard_neg_smoke" if smoke else "bird_v2_hard_neg"
        (C.RUN_DIR / f"{name}_ep{ep}.json").write_text(
            json.dumps({"quantiles": quantiles, "paths": [str(p) for p in hard]}), encoding="utf-8")
        return loader_for(train_ds, bs)          # fresh workers see the new pools

    loader = R.train_student(student, teacher, loader_for(train_ds, bs), loss_fn, eval_fn, device,
                             epochs=s_epochs, lr=args.lr, use_amp=args.amp, best_path=rep_path,
                             eval_every=args.eval_every, max_steps=max_steps, warmup=3,
                             after_epoch=after_epoch, last_path=last_path,
                             resume_path=resume_student, hnm_ds=train_ds)

    # ---- stage 3: fold + align + QAT + export ----
    R.load_model_ckpt(student, rep_path)
    deploy = student.to_deploy_z8net(verify_tol=1e-4)
    R.align_int16_dynamic_range(deploy, loader, device, n_batches=2 if smoke else 16)
    metrics = R.train_qat(deploy, teacher, loader, qat_loss_fn, eval_fn, device, epochs=q_epochs,
                          lr=args.qat_lr, best_path=qat_path, epoch_offset=s_epochs,
                          max_steps=max_steps)

    cal = [cub_val[i]["image"] for i in range(min(len(cub_val), 2 if smoke else 16))]
    neg_cal = NegImageDataset(sel_coco[: 1 if smoke else 4])
    cal += [neg_cal[i]["image"] for i in range(len(neg_cal))]
    info = C.export_and_verify(deploy, VARIANT, out, [torch.stack(cal)], metrics=metrics)
    print(f"[done] elapsed={time.time()-t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
