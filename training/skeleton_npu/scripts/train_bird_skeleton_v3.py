#!/usr/bin/env python3
"""
train_bird_skeleton_v3.py -- Bird 0x20 v3: fine-tune the v2 RepVGG student against
wing/plumage eye drift (frozen v2 teacher KD + real Z8 data + intra-bird head-FP loss +
two mining rounds) -> fold -> INT16 range alignment -> QAT -> export.

The real-Z8 eval split is never read here.

Smoke:  python train_bird_skeleton_v3.py --smoke --steps 2
Full:   python train_bird_skeleton_v3.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "cuda"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"          # inherited by loader workers
sys.dont_write_bytecode = True

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import math                                                      # noqa: E402
import time                                                      # noqa: E402
from functools import partial                                    # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Sequence           # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torch.nn.functional as F                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import repvgg_kd as R                                            # noqa: E402
import train_bird_skeleton_v2 as V2                              # noqa: E402
from prepare_z8_real_birds import (                              # noqa: E402
    DATA_DIR, SMOKE_DATA_DIR, load_manifest, record_arrays,
)
from train_bird_skeleton import CUBBirdDataset                   # noqa: E402
from train_people_skeleton_v2 import (                           # noqa: E402
    NegImageDataset, _even_subset, _fast_to_np2k_input, _load_rgb,
)
from yuv420_augment import (                                     # noqa: E402
    augment_sample, bark_strip_occlusion, random_horizontal_flip, random_scale_crop_shift,
)

VARIANT, N_KP = V2.VARIANT, V2.N_KP
HEAD_CLS = 4                  # left_eye, right_eye, beak, crown
HEAD_DIST = 22.0              # px in 384x256
WING_DIST = 28.0
REAL_REPEAT = 3
OFFENDER_REPEAT = 4
DRIFT_SCORE_W = 0.20
W, H = 384, 256


# --------------------------------------------------------------------------
# spatial masks
# --------------------------------------------------------------------------
def _cells(gh: int, gw: int, stride: float):
    yy, xx = np.mgrid[0:gh, 0:gw]
    return (xx + 0.5) * stride, (yy + 0.5) * stride


def intra_non_head(kps: np.ndarray, vis: np.ndarray, boxes: np.ndarray, human: bool,
                   ignore: np.ndarray, gh: int, gw: int, stride: float) -> np.ndarray:
    """Cells on a bird's body/wing/tail that are far from every known head point.

    A bird contributes only if its head is known: any head keypoint for human
    annotations, at least one eye for pseudo-labels.
    """
    px, py = _cells(gh, gw, stride)
    region = np.zeros((gh, gw), bool)
    blocked = np.zeros((gh, gw), bool)

    def near(p, r):
        return np.hypot(px - p[0], py - p[1]) <= r

    for i in range(kps.shape[0]):
        x, y, bw, bh = boxes[i]
        in_box = ((px >= x) & (px <= x + bw) & (py >= y) & (py <= y + bh)
                  if bw >= 8 and bh >= 8 else np.zeros_like(region))
        eligible = bool((vis[i, :HEAD_CLS if human else 2] > 0.5).any())
        if eligible:
            region |= in_box
            for j in (4, 5, 6):
                if vis[i, j] > 0.5:
                    region |= near(kps[i, j], WING_DIST)
        else:
            blocked |= in_box
        for j in range(HEAD_CLS):
            if vis[i, j] > 0.5:
                blocked |= near(kps[i, j], HEAD_DIST)
    for p in ignore:
        blocked |= near(p, HEAD_DIST)
    return region & ~blocked


def ignore_mask(points: np.ndarray, gh: int, gw: int, stride: float) -> np.ndarray:
    """``(HEAD_CLS, gh, gw)`` "unlabelled here" mask for ``compute_loss_v3``."""
    px, py = _cells(gh, gw, stride)
    m = np.zeros((gh, gw), bool)
    for p in points:
        m |= np.hypot(px - p[0], py - p[1]) <= HEAD_DIST
    return np.repeat(m[None], HEAD_CLS, axis=0).astype(np.float32)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
class Sample:
    __slots__ = ("path", "kps", "vis", "boxes", "human", "ignore", "repeat")

    def __init__(self, path, kps, vis, boxes, human: bool, ignore=(), repeat: int = 1):
        self.path, self.kps, self.vis, self.boxes = Path(path), kps, vis, boxes
        self.human, self.repeat = human, repeat
        self.ignore = np.asarray(ignore, np.float64).reshape(-1, 2)

    def eyes(self) -> np.ndarray:
        return self.kps[:, :2][self.vis[:, :2] > 0.5].reshape(-1, 2)


class BirdV3Dataset(V2.BirdV2Dataset):
    """v2 augmentation pipeline plus intra-bird masks and repeatable samples."""

    def __init__(self, samples: Sequence[Sample], neg_coco, neg_bird, seed: int = 0):
        super().__init__([], neg_coco, neg_bird, seed=seed)
        self.samples = list(samples)
        self.offenders: set = set()
        self._reindex()

    def _reindex(self) -> None:
        self.index: List[int] = []
        for i, s in enumerate(self.samples):
            n = s.repeat * (OFFENDER_REPEAT if str(s.path) in self.offenders else 1)
            self.index += [i] * n

    def add_offenders(self, paths: Sequence[str]) -> None:
        self.offenders.update(paths)
        self._reindex()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, key) -> Dict[str, Any]:
        epoch, pos = key if isinstance(key, tuple) else (0, key)
        rng = np.random.default_rng(self.seed * 100003 + epoch * 999983 + pos)
        use_neg = rng.random() < self.neg_prob
        n_ign = 0
        human = True
        if use_neg:
            pool = self.neg_pools[int(rng.integers(0, len(self.neg_pools)))]
            img = _load_rgb(pool[int(rng.integers(0, len(pool)))])
            kps, vis, boxes = np.zeros((0, N_KP, 2)), np.zeros((0, N_KP)), np.zeros((0, 4))
        else:
            s = self.samples[self.index[pos]]
            img = _load_rgb(s.path)
            human, n_ign = s.human, len(s.ignore)
            # ignore points ride through the geometry as extra one-point instances
            ik = np.zeros((n_ign, N_KP, 2))
            iv = np.zeros((n_ign, N_KP))
            ik[:, 0], iv[:, 0] = s.ignore, 1.0
            kps = np.concatenate([s.kps, ik])
            vis = np.concatenate([s.vis, iv])
            boxes = np.concatenate([s.boxes, np.zeros((n_ign, 4))])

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

        n = kps.shape[0] - n_ign
        ignore = kps[n:][vis[n:] > 0.5].reshape(-1, 2)
        kps, vis, boxes = kps[:n], vis[:n], boxes[:n]
        t = V2.encode_birds(kps, vis, boxes, self.spec, W, H)
        t["intra1"] = torch.from_numpy(intra_non_head(kps, vis, boxes, human, ignore, 16, 24, 16.0))
        t["intra2"] = torch.from_numpy(intra_non_head(kps, vis, boxes, human, ignore, 8, 12, 32.0))
        t["ig1"] = torch.from_numpy(ignore_mask(ignore, 16, 24, 16.0))
        t["ig2"] = torch.from_numpy(ignore_mask(ignore, 8, 12, 32.0))
        return {"image": torch.from_numpy(_fast_to_np2k_input(img)), **t,
                "is_neg": torch.tensor(float(use_neg), dtype=torch.float32)}


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------
_STEP: Dict[str, torch.Tensor] = {}          # masks of the current batch, for the KD term


def anti_drift_loss(out, targets, n_classes: int) -> torch.Tensor:
    """Push head/eye joint scores to 0 on intra-bird non-head cells (classes 0..3 only)."""
    total = out["head1"].new_zeros(()).float()
    for head, tkey, mkey in (("head1", "t1", "intra1"), ("head2", "t2", "intra2")):
        pred = C.split_head(out[head].float(), n_classes)
        tgt = targets[tkey].float().view(pred.shape)
        B = pred.shape[0]
        head_pos = (tgt[:, :, 5:5 + HEAD_CLS] > 0.5).any(2).any(1, keepdim=True)
        mask = (targets[mkey][:, None] & ~head_pos).expand(-1, 2, -1, -1)
        # where another class is positive, objectness is left alone
        obj = torch.where(tgt[:, :, 4] > 0.1, pred[:, :, 4].detach(), pred[:, :, 4])
        p = (torch.sigmoid(obj).unsqueeze(2)
             * torch.sigmoid(pred[:, :, 5:5 + HEAD_CLS])).clamp(1e-6, 1.0 - 1e-6)
        jn = p.pow(2.0) * (-torch.log1p(-p)) * mask.unsqueeze(2).float()
        flat = jn.reshape(B, -1)
        total = total + jn.sum() / (B * 4.0) + flat.topk(8, dim=1).values.mean()
    return total


def install_hooks(wing_neg_weight: float) -> None:
    """Route the new target masks through the shared loops of ``repvgg_kd``."""
    R.TARGET_KEYS = R.TARGET_KEYS + ("intra1", "intra2")
    base_kd = R.compute_kd_loss

    def kd_with_intra(student_out, teacher_out, n_classes, is_neg, **kw):
        total, parts = base_kd(student_out, teacher_out, n_classes, is_neg, **kw)
        temp, logit_w = kw.get("temp", 2.0), kw.get("logit_w", 0.6)
        extra = total.new_zeros(())
        for head, mkey in (("head1", "intra1"), ("head2", "intra2")):
            s = C.split_head(student_out[head].float(), n_classes)
            t = C.split_head(teacher_out[head].detach().float(), n_classes)
            eye = (torch.sigmoid(t[:, :, 4:5]) * torch.sigmoid(t[:, :, 5:7])).amax(dim=(1, 2))
            sel = (_STEP[mkey] & (eye < 0.05))[:, None].expand(-1, 2, -1, -1).float()
            kl = (R._soft_kl(s[:, :, 4], t[:, :, 4], temp)
                  + R._soft_kl(s[:, :, 5:5 + HEAD_CLS], t[:, :, 5:5 + HEAD_CLS], temp).mean(2))
            extra = extra + (kl * sel).sum() / sel.sum().clamp_min(1.0) * temp * temp
        total = total + 2.0 * logit_w * extra
        parts["kd_intra"] = float(extra.detach())
        return total, parts

    R.compute_kd_loss = kd_with_intra


def make_loss(spec, paf_weight: float, wing_neg_weight: float):
    base = partial(R.compute_loss_v3, n_classes=spec.n_classes, spec=spec, box_cls_id=7,
                   cls_weights=V2.CLS_WEIGHTS, paf_weight=paf_weight)

    def loss_fn(out, targets):
        _STEP["intra1"], _STEP["intra2"] = targets["intra1"], targets["intra2"]
        total, parts = base(out, targets)
        drift = anti_drift_loss(out, targets, spec.n_classes)
        parts["drift"] = float(drift.detach())
        return total + wing_neg_weight * drift, parts

    return loss_fn


# --------------------------------------------------------------------------
# drift measurement and mining
# --------------------------------------------------------------------------
def far_eye_score(dets, eyes: np.ndarray) -> float:
    """Highest eye confidence located > HEAD_DIST from every true eye."""
    return max((d[0] for d in dets[0] + dets[1]
                if all(math.hypot(d[1] - e[0], d[2] - e[1]) > HEAD_DIST for e in eyes)),
               default=0.0)


@torch.no_grad()
def drift_rate(model, loaders, device, spec, conf: float = 0.25) -> float:
    rates = []
    for loader in loaders.values():
        n = bad = 0
        for batch in loader:
            out = model(batch["image"].to(device, non_blocking=True))
            h1 = out["head1"].float().cpu().numpy()
            h2 = out["head2"].float().cpu().numpy()
            kps, vis = batch["kps"].numpy(), batch["vis"].numpy()
            for b in range(h1.shape[0]):
                eyes = kps[b, :2][vis[b, :2] > 0.5]
                if len(eyes):
                    dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=conf)
                    n += 1
                    bad += int(far_eye_score(dets, eyes) >= conf)
        rates.append(bad / max(n, 1))
    return float(np.mean(rates)) if rates else 0.0


class MineDataset(torch.utils.data.Dataset):
    def __init__(self, samples: Sequence[Sample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        from PIL import Image
        with Image.open(self.samples[i].path) as im:
            ow, oh = im.size
            img = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
        return {"image": torch.from_numpy(_fast_to_np2k_input(img)), "i": i,
                "scale": torch.tensor([W / ow, H / oh], dtype=torch.float64)}


@torch.no_grad()
def mine_offenders(model, samples: Sequence[Sample], device, spec, *, batch_size: int,
                   num_workers: int, top_k: int) -> List[str]:
    """Positive images where the student fires an eye away from all true eyes."""
    ds = MineDataset(samples)
    loader = C.make_loader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    scored = []
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        h1 = out["head1"].float().cpu().numpy()
        h2 = out["head2"].float().cpu().numpy()
        for b in range(h1.shape[0]):
            s = ds.samples[int(batch["i"][b])]
            eyes = s.eyes() * batch["scale"][b].numpy()
            dets = C.decode_skeleton_boxes(h1[b], h2[b], spec, conf_thr=0.20)
            score = far_eye_score(dets, eyes)
            if score >= 0.20:
                scored.append((score, str(s.path)))
    scored.sort(reverse=True)
    print(f"[mine-drift] scanned={len(ds)} offenders={len(scored)} "
          f"kept={min(len(scored), top_k)}", flush=True)
    return [p for _, p in scored[:top_k]]


def wild_samples(path: Path) -> List[Sample]:
    """Reuse the v2 COCO-wild pseudo-label cache."""
    img_dir = C.COCO_DIR / "images" / "train2017"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Sample(img_dir / r["file_name"], np.asarray(r["kps"], np.float64),
                   np.asarray(r["vis"], np.float64), np.asarray(r["boxes"], np.float64), False)
            for r in data["images"]]


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--resume-student", action="store_true", help="continue from student_last")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--qat-epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epoch-samples", type=int, default=24000, help="0 = full dataset")
    ap.add_argument("--mine-epochs", default="15,30")
    ap.add_argument("--mine-scan", type=int, default=0, help="0 = all positive images")
    ap.add_argument("--wing-neg-weight", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--final-lr", type=float, default=1e-5)
    ap.add_argument("--qat-lr", type=float, default=1.0e-4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--val-samples", type=int, default=500)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smoke = args.smoke
    if smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA")
    torch.backends.cudnn.benchmark = True
    bs = 2 if smoke else args.batch_size
    nw = 0 if smoke else args.num_workers
    max_steps = args.steps if smoke else None
    s_epochs = 2 if smoke else args.epochs
    q_epochs = 1 if smoke else args.qat_epochs
    mine_epochs = [1, 2] if smoke else R.parse_epochs(args.mine_epochs)
    spec = C.p2q.VARIANTS[VARIANT]
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_smoke" if smoke else ""
    teacher_path = C.RUN_DIR / "bird_v2_teacher_best.pt"
    v2_rep = C.RUN_DIR / "bird_v2_rep_best.pt"
    rep_path = C.RUN_DIR / f"bird_v3_rep{tag}_best.pt"
    qat_path = C.RUN_DIR / f"bird_v3_qat{tag}_best.pt"
    last_path = C.RUN_DIR / f"bird_v3_student{tag}_last.pt"
    out = Path(args.out) if args.out else (
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "bird_skeleton_0x20_v3.bin")
    if out.name in ("bird_skeleton_0x20.bin", "bird_skeleton_0x20_v2.bin"):
        raise SystemExit(f"refusing to overwrite an earlier export: {out}")
    manifest = Path(args.manifest) if args.manifest else DATA_DIR / "manifest.json"
    if smoke and not args.manifest and (SMOKE_DATA_DIR / "manifest.json").is_file():
        manifest = SMOKE_DATA_DIR / "manifest.json"
    needed = [teacher_path, manifest] + ([] if args.from_scratch else [v2_rep])
    if args.resume_student:
        needed.append(last_path)
    for p in needed:
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")
    t_start = time.time()

    # ---- frozen teacher ----
    teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small", pretrained=False)
    R.load_model_ckpt(teacher, teacher_path)
    teacher.to(device).eval().requires_grad_(False)

    # ---- data ----
    cub = CUBBirdDataset(root=C.CUB_DIR, split="train", augment=True,
                         max_samples=(6 if smoke else None), neg_limit=0)
    samples = [Sample(C.CUB_DIR / "images" / rel, k.reshape(1, N_KP, 2), v.reshape(1, N_KP),
                      b.reshape(1, 4), True) for rel, k, v, b in cub.items]
    n_cub = len(samples)
    nab = V2.load_nabirds()
    if nab is None and not smoke:
        raise SystemExit(f"NABirds not found under {V2.NABIRDS_DIR}")
    nab_train, nab_test = nab if nab is not None else ([], [])
    samples += [Sample(p, k, v, b, True) for p, k, v, b in (nab_train[:6] if smoke else nab_train)]
    n_nab = len(samples) - n_cub
    real = [r for r in load_manifest(manifest) if r["split"] == "train" and r["labelled"]]
    real = [Sample(r["path"], *record_arrays(r), False, r["ignore_eye_points"], REAL_REPEAT)
            for r in (real[:6] if smoke else real)]
    samples += real

    neg_coco_train, wild_records = V2.load_coco_bird_index("val" if smoke else "train")
    neg_coco_val, _ = V2.load_coco_bird_index("val")
    neg_bird_train, neg_bird_val, _ = V2.bird_negative_splits()
    if smoke:
        neg_coco_train, neg_bird_train = neg_coco_train[:32], neg_bird_train[:32]
        wild_records = wild_records[:16]
    pseudo_path = (C.SMOKE_EXPORT_DIR / "coco_bird_pseudo_v3_smoke.json" if smoke
                   else C.WORKSPACE / "datasets" / "coco_bird_pseudo_v2.json")
    if smoke or not pseudo_path.is_file():
        V2.pseudo_label(teacher, wild_records, pseudo_path, device, bs, nw)
        wild_dir = C.COCO_DIR / "images" / ("val2017" if smoke else "train2017")
    else:
        wild_dir = C.COCO_DIR / "images" / "train2017"
    wild = wild_samples(pseudo_path)
    for s in wild:
        s.path = wild_dir / s.path.name
    samples += wild
    print(f"[data] cub={n_cub} nabirds={n_nab} z8_train={len(real)} (x{REAL_REPEAT}) "
          f"coco_wild={len(wild)} neg_coco={len(neg_coco_train)} "
          f"neg_bird={len(neg_bird_train)}", flush=True)

    val_n = 4 if smoke else args.val_samples
    cub_val = V2.BirdValDataset(max_samples=val_n)
    val_loaders = {"cub": C.make_loader(cub_val, batch_size=bs, shuffle=False)}
    if nab_test:
        nab_val = V2.BirdEvalDataset(V2.nabirds_eval_split(nab_test, val_n, final=False))
        val_loaders["nabirds"] = C.make_loader(nab_val, batch_size=bs, shuffle=False)
    sel_coco = _even_subset(neg_coco_val[0::2], 4 if smoke else 300)
    sel_bird = neg_bird_val[:4] if smoke else neg_bird_val
    neg_coco_loader = C.make_loader(NegImageDataset(sel_coco), batch_size=bs, shuffle=False)
    neg_bird_loader = C.make_loader(NegImageDataset(sel_bird), batch_size=bs, shuffle=False)

    def eval_fn(model):
        res = V2.evaluate_bird_v2(model, val_loaders, neg_coco_loader, neg_bird_loader, device)
        drift = drift_rate(model, val_loaders, device, spec)
        res["wing_drift_eye_rate"] = round(drift, 4)
        res["score"] = round(res["score"] - DRIFT_SCORE_W * drift, 4)
        return res

    install_hooks(args.wing_neg_weight)
    loss_fn = make_loss(spec, 0.5, args.wing_neg_weight)
    qat_loss_fn = make_loss(spec, 0.3, args.wing_neg_weight)
    cosine = R._warm_cosine
    R._warm_cosine = partial(cosine, floor=args.final_lr / args.lr)

    train_ds = BirdV3Dataset(samples, neg_coco_train, neg_bird_train, seed=args.seed)

    def new_loader():
        return R.make_epoch_loader(train_ds, bs, nw, drop_last=not smoke,
                                   epoch_samples=0 if smoke else args.epoch_samples,
                                   seed=args.seed)

    # offenders are searched only in CUB, NABirds and real-Z8 training images
    candidates = [s for s in samples[:n_cub + n_nab + len(real)] if len(s.eyes())]

    def mine_file(ep: int) -> Path:
        return C.RUN_DIR / f"bird_v3_mine{tag}_ep{ep}.json"

    def after_epoch(ep: int, ema: R.ModelEMA):
        if ep not in mine_epochs:
            return None
        rng = np.random.default_rng(args.seed + ep)
        max_scan = 16 if smoke else 6000
        pools: List[Path] = []
        for pool in (neg_bird_train, neg_coco_train):
            n = min(len(pool), max_scan // 2)
            pools += [pool[int(i)] for i in rng.choice(len(pool), size=n, replace=False)]
        hard, quantiles = R.mine_hard_negatives(
            ema.module, pools, device, max_scan=max_scan, top_k=8 if smoke else 1000,
            batch_size=bs, num_workers=nw, seed=args.seed + ep)
        train_ds.add_hard_negatives(hard, weight=4)
        scan = candidates
        limit = 8 if smoke else args.mine_scan
        if limit and limit < len(scan):
            scan = [scan[int(i)] for i in rng.choice(len(scan), size=limit, replace=False)]
        offenders = mine_offenders(ema.module, scan, device, spec, batch_size=bs,
                                   num_workers=nw, top_k=8 if smoke else 3000)
        train_ds.add_offenders(offenders)
        mine_file(ep).write_text(json.dumps({"quantiles": quantiles, "offenders": offenders}),
                                 encoding="utf-8")
        return new_loader()

    # ---- RepVGG student ----
    student = R.RepZ8SkeletonNet(VARIANT, use_paf_aux=True, kd_dim=teacher.fpn_dim)
    if args.from_scratch:
        base = C.p2q.Z8SkeletonNet(VARIANT, use_paf_aux=True)
        C.init_backbone_from_stock(base, VARIANT)
        student.load_from_z8net_state(base.state_dict())
        print("[init] stock backbone", flush=True)
    else:
        R.load_model_ckpt(student, v2_rep)
        print(f"[warm-start] {v2_rep}", flush=True)
    if args.resume_student:
        done = torch.load(str(last_path), map_location="cpu", weights_only=False)["epoch"]
        for ep in mine_epochs:
            if ep <= done and mine_file(ep).is_file():
                train_ds.add_offenders(
                    json.loads(mine_file(ep).read_text(encoding="utf-8"))["offenders"])

    loader = R.train_student(student, teacher, new_loader(), loss_fn, eval_fn, device,
                             epochs=s_epochs, lr=args.lr, use_amp=args.amp, best_path=rep_path,
                             eval_every=args.eval_every, max_steps=max_steps, warmup=3,
                             after_epoch=after_epoch, last_path=last_path,
                             resume_path=last_path if args.resume_student else None,
                             hnm_ds=train_ds)
    R._warm_cosine = cosine

    # ---- fold + align + QAT + export ----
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
    print(f"[done] elapsed={time.time() - t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
