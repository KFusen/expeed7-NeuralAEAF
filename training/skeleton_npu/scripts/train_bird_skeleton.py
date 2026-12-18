#!/usr/bin/env python3
"""
train_bird_skeleton.py -- Production Bird 7-point skeleton + bird_body trainer (0x20 slot).

Canonical 8-class schema (matching qdata_vehicle.bin 26ch = 2*(5+8) heads):
    0: left_eye   (CUB part 7)      4: left_wing  (CUB part 9)
    1: right_eye  (CUB part 11)     5: right_wing (CUB part 13)
    2: beak       (CUB part 2)      6: tail       (CUB part 14)
    3: crown      (CUB part 5)      7: bird_body  (CUB bounding_boxes.txt)

Smoke test (2 CUDA steps):
    python training/skeleton_npu/scripts/train_bird_skeleton.py --smoke --steps 2

Full RTX 5070 Ti training:
    python training/skeleton_npu/scripts/train_bird_skeleton.py --epochs 35 --qat-epochs 10 --batch-size 32 --amp
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                            # noqa: E402
from yuv420_augment import (                   # noqa: E402
    augment_sample,
    random_horizontal_flip,
    random_scale_crop_shift,
    to_np2k_input,
)

CUB_PARTS = (7, 11, 2, 5, 9, 13, 14)


# --------------------------------------------------------------------------
# CUB metadata
# --------------------------------------------------------------------------
def load_cub_metadata(root: Path):
    images: Dict[int, str] = {}
    with open(root / "images.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                i, rel = line.split(" ", 1)
                images[int(i)] = rel.strip()
    parts: Dict[int, Dict[int, tuple]] = defaultdict(dict)
    with open(root / "part_locs.txt", "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if len(t) == 5:
                parts[int(t[0])][int(t[1])] = (float(t[2]), float(t[3]), int(t[4]))
    bboxes: Dict[int, Tuple[float, float, float, float]] = {}
    bb_path = root / "bounding_boxes.txt"
    if bb_path.exists():
        with open(bb_path, "r", encoding="utf-8") as f:
            for line in f:
                t = line.split()
                if len(t) == 5:
                    bboxes[int(t[0])] = (float(t[1]), float(t[2]), float(t[3]), float(t[4]))
    split: Dict[int, int] = {}
    with open(root / "train_test_split.txt", "r", encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if len(t) == 2:
                split[int(t[0])] = int(t[1])
    return images, parts, bboxes, split


class CUBBirdDataset(torch.utils.data.Dataset):
    """CUB 7-keypoint + bird_body dataset with hard negatives & NP2K BGR input."""

    def __init__(self, root: Path = C.CUB_DIR, spec: Optional[object] = None,
                 split: str = "train", size: Tuple[int, int] = (384, 256),
                 augment: bool = True, max_samples: Optional[int] = None,
                 neg_limit: int = 2000, neg_prob: float = 0.20, seed: int = 0):
        self.root = Path(root)
        self.spec = spec or C.p2q.VARIANTS["bird_0x20"]
        self.size = size
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        images, parts, bboxes, splitmap = load_cub_metadata(self.root)
        want = 1 if split == "train" else 0
        items: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        for img_id in sorted(images):
            if splitmap.get(img_id, -1) != want:
                continue
            pm = parts.get(img_id, {})
            kps = np.zeros((len(CUB_PARTS), 2), dtype=np.float64)
            vis = np.zeros(len(CUB_PARTS), dtype=np.float64)
            nvis = 0
            for j, pid in enumerate(CUB_PARTS):
                if pid in pm:
                    x, y, v = pm[pid]
                    kps[j] = (x, y)
                    vis[j] = 1.0 if v > 0 else 0.0
                    nvis += int(vis[j])
            if nvis >= 3:
                bb = np.array(bboxes.get(img_id, (0.0, 0.0, 0.0, 0.0)), dtype=np.float64)
                items.append((images[img_id], kps, vis, bb))
        if max_samples is not None:
            if split != "train" and len(items) > max_samples:
                stride = max(1, len(items) // max_samples)
                items = items[::stride][:max_samples]
            else:
                items = items[:max_samples]
        self.items = items
        self.negatives = C.image_paths(C.NEG_DIR, limit=neg_limit) if split == "train" else []
        self.neg_prob = neg_prob if (split == "train" and self.negatives) else 0.0
        if not self.items:
            raise RuntimeError(f"no CUB {split} samples under {self.root}")

    def __len__(self) -> int:
        return len(self.items)

    def _load_rgb_raw(self, path: Path) -> Tuple[np.ndarray, Tuple[int, int]]:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            ow, oh = im.size
            if not self.augment:
                im = im.resize((self.size[0], self.size[1]), Image.BILINEAR)
            return np.asarray(im, dtype=np.uint8), (ow, oh)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed * 100003 + self.epoch * 999983 + idx)
        W, H = self.size
        use_neg = bool(self.negatives) and rng.random() < self.neg_prob
        if use_neg:
            p = self.negatives[int(rng.integers(0, len(self.negatives)))]
            from PIL import Image
            with Image.open(p) as im:
                img = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), dtype=np.uint8)
            kps = np.zeros((len(CUB_PARTS), 2), dtype=np.float64)
            vis = np.zeros(len(CUB_PARTS), dtype=np.float64)
            box = np.zeros((1, 4), dtype=np.float64)
            if self.augment:
                img, kps, vis, _ = augment_sample(img, kps, vis, rng=rng, enable_bark=False)
        else:
            rel, kps0, vis0, bb0 = self.items[idx]
            img, (ow, oh) = self._load_rgb_raw(self.root / "images" / rel)
            kps = kps0.copy()
            vis = vis0.copy()
            box = bb0.reshape(1, 4).copy()
            if self.augment:
                img, kps, vis, box, _ = random_scale_crop_shift(
                    img, kps, vis, box, out_size=(W, H),
                    scale_range=(0.75, 1.25), distant_prob=0.25,
                    distant_scale=(0.35, 0.72), rng=rng)
                img, kps, vis, box, _ = random_horizontal_flip(
                    img, kps, vis, box, flip_pairs=C.BIRD_FLIP_PAIRS, rng=rng, p=0.5)
                force = (0 if rng.random() < 0.5 else 1) if rng.random() < 0.45 else None
                img, kps, vis, _ = augment_sample(
                    img, kps, vis, rng=rng, enable_bark=True, bark_prob=0.50,
                    protect=(2, 3, 4, 5, 6), force_occlude=force)
            else:
                sx, sy = W / max(float(ow), 1.0), H / max(float(oh), 1.0)
                kps[:, 0] *= sx
                kps[:, 1] *= sy
                box[:, 0] *= sx
                box[:, 1] *= sy
                box[:, 2] *= sx
                box[:, 3] *= sy

        x = to_np2k_input(img)
        # Scale keypoint virtual box sizes gently with bird body size
        bw_body, bh_body = float(box[0, 2]), float(box[0, 3])
        body_scale = math.sqrt(max(bw_body * bh_body, 400.0)) / 140.0 if (bw_body > 4 and bh_body > 4) else 1.0
        body_scale = float(np.clip(body_scale, 0.55, 1.35))
        kp_sizes = [float(np.clip(s * body_scale, 8.0, 64.0)) for s in C.BIRD_KP_SIZES]

        extra_boxes = []
        if bw_body >= 8.0 and bh_body >= 8.0:
            bcx = float(box[0, 0] + bw_body * 0.5)
            bcy = float(box[0, 1] + bh_body * 0.5)
            extra_boxes.append((7, bcx, bcy, bw_body, bh_body, 1.0))

        t = C.build_targets(kps, vis, self.spec, W, H, kp_sizes=kp_sizes, extra_boxes=extra_boxes)
        paf1 = C.build_paf(kps, vis, C.BIRD_LIMBS, len(CUB_PARTS), 16, 24, 16.0)
        paf2 = C.build_paf(kps, vis, C.BIRD_LIMBS, len(CUB_PARTS), 8, 12, 32.0)
        return {
            "image": torch.from_numpy(x),
            "t1": t["t1"], "t2": t["t2"],
            "paf1": paf1, "paf2": paf2,
            "kps": torch.from_numpy(kps.astype(np.float32)),
            "vis": torch.from_numpy(vis.astype(np.float32)),
            "body_box": torch.from_numpy(box[0].astype(np.float32)),
        }


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate_bird(model: torch.nn.Module, val_loader, device: torch.device,
                  conf_thr: float = 0.25) -> Dict[str, Any]:
    model.eval()
    spec = C.p2q.VARIANTS["bird_0x20"]
    n_total = 0
    val_loss = 0.0
    n_batches = 0
    kp_hits = np.zeros(7, dtype=np.int64)
    kp_vis = np.zeros(7, dtype=np.int64)
    eye_errs: List[float] = []
    eye_hits = 0
    eye_total = 0
    body_hits = 0
    body_total = 0
    body_ious: List[float] = []

    for batch in val_loader:
        imgs = batch["image"].to(device, non_blocking=True)
        out = model(imgs)
        t_dev = {k: batch[k].to(device, non_blocking=True) for k in ("t1", "t2", "paf1", "paf2")}
        loss, _ = C.compute_loss(out, t_dev, spec.n_classes, paf_weight=0.5)
        val_loss += float(loss.item())
        n_batches += 1

        h1_np = out["head1"].float().cpu().numpy()
        h2_np = out["head2"].float().cpu().numpy()
        kps_np = batch["kps"].numpy()
        vis_np = batch["vis"].numpy()
        bb_np = batch["body_box"].numpy()

        for b in range(imgs.shape[0]):
            n_total += 1
            dets = C.decode_skeleton_boxes(h1_np[b], h2_np[b], spec, conf_thr=conf_thr)
            # per-keypoint recall@15px
            for j in range(7):
                if vis_np[b, j] > 0.5:
                    kp_vis[j] += 1
                    gx, gy = float(kps_np[b, j, 0]), float(kps_np[b, j, 1])
                    if dets[j]:
                        best = min(math.hypot(d[1] - gx, d[2] - gy) for d in dets[j][:2])
                        if best < 15.0:
                            kp_hits[j] += 1
            # combined bird eye (any visible eye matched by class 0 or 1)
            vis_eyes = [(float(kps_np[b, j, 0]), float(kps_np[b, j, 1]))
                        for j in (0, 1) if vis_np[b, j] > 0.5]
            if vis_eyes:
                eye_total += 1
                eye_dets = sorted(dets[0] + dets[1], key=lambda x: x[0], reverse=True)
                if eye_dets:
                    cx, cy = eye_dets[0][1], eye_dets[0][2]
                    err = min(math.hypot(cx - ex, cy - ey) for ex, ey in vis_eyes)
                    if err < 15.0:
                        eye_hits += 1
                        eye_errs.append(err)
            # bird_body (cls 7)
            bx, by, bw, bh = [float(v) for v in bb_np[b]]
            if bw > 4.0 and bh > 4.0:
                body_total += 1
                gt = (bx + bw * 0.5, by + bh * 0.5, bw, bh)
                if dets[7]:
                    best_iou = max(C.box_iou_cxcywh(d[1:], gt) for d in dets[7][:2])
                else:
                    best_iou = 0.0
                body_ious.append(best_iou)
                if best_iou >= 0.50:
                    body_hits += 1

    kp_rec = {C.BIRD_CLASSES[j]: round(float(kp_hits[j]) / max(int(kp_vis[j]), 1), 4)
              for j in range(7)}
    mean_kp_rec = float(kp_hits.sum()) / max(int(kp_vis.sum()), 1)
    eye_rec = float(eye_hits) / max(eye_total, 1)
    body_rec = float(body_hits) / max(body_total, 1)
    eye_med = float(np.median(eye_errs)) if eye_errs else 999.0
    score = 0.45 * eye_rec + 0.35 * body_rec + 0.20 * mean_kp_rec
    return {
        "n": n_total,
        "val_loss": round(val_loss / max(n_batches, 1), 5),
        "eye_recall_15px": round(eye_rec, 4),
        "eye_med_px": round(eye_med, 2),
        "body_recall_iou50": round(body_rec, 4),
        "body_mean_iou": round(float(np.mean(body_ious)) if body_ious else 0.0, 4),
        "kp_recall_15px": round(mean_kp_rec, 4),
        "per_kp": kp_rec,
        "score": round(score, 4),
    }


# --------------------------------------------------------------------------
# train loop
# --------------------------------------------------------------------------
def _run_epoch(model, loader, opt, device, paf_weight: float, use_amp: bool,
               max_steps: Optional[int] = None) -> Tuple[float, Dict[str, float]]:
    model.train()
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tot_loss = 0.0
    n_steps = 0
    last_parts: Dict[str, float] = {}
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        tgts = {k: batch[k].to(device, non_blocking=True) for k in ("t1", "t2", "paf1", "paf2")}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
            out = model(imgs)
            loss, parts = C.compute_loss(out, tgts, model.spec.n_classes, paf_weight=paf_weight)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        tot_loss += float(loss.detach())
        last_parts = parts
        n_steps += 1
        if max_steps is not None and n_steps >= max_steps:
            break
    return tot_loss / max(n_steps, 1), last_parts


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--qat-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--val-samples", type=int, default=300)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-init-backbone", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.smoke and device.type != "cuda":
        raise SystemExit("smoke test requires CUDA (RTX 5070 Ti)")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"[cuda] {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} torch={torch.__version__}", flush=True)

    train_ds = CUBBirdDataset(
        root=C.CUB_DIR, split="train", augment=True,
        max_samples=(6 if args.smoke else args.max_samples),
        neg_limit=(60 if args.smoke else 2000), seed=args.seed)
    val_ds = CUBBirdDataset(
        root=C.CUB_DIR, split="test", augment=False,
        max_samples=(4 if args.smoke else args.val_samples), seed=args.seed)
    print(f"[data] CUB train={len(train_ds)} hard_neg={len(train_ds.negatives)} val={len(val_ds)}", flush=True)

    bs = 2 if args.smoke else args.batch_size
    nw = 0 if args.smoke else args.num_workers
    train_loader = C.make_loader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, drop_last=(not args.smoke))
    val_loader = C.make_loader(val_ds, batch_size=bs, shuffle=False, num_workers=0, drop_last=False)

    model = C.p2q.Z8SkeletonNet("bird_0x20", use_paf_aux=True)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)
        print(f"[resume] loaded {args.resume}", flush=True)
    elif not args.no_init_backbone:
        bi = C.init_backbone_from_stock(model, "bird_0x20")
        print(f"[init] loaded {bi['n_trunk']} stock trunk layers from {bi['stock_path']}", flush=True)
    model = model.to(device)
    print(f"[model] bird_0x20 params={model.n_parameters():,} exportable={model.exportable_parameters():,}", flush=True)

    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    best_fp32_path = C.RUN_DIR / ("bird_smoke.pt" if args.smoke else "bird_best.pt")
    best_qat_path = C.RUN_DIR / ("bird_smoke_qat.pt" if args.smoke else "bird_qat_best.pt")

    t_start = time.time()
    best_metrics: Dict[str, Any] = {}

    if args.smoke:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        n1 = max(1, args.steps - 1)
        n2 = max(1, args.steps - n1)
        loss1, p1 = _run_epoch(model, train_loader, opt, device, 0.5, False, max_steps=n1)
        print(f"  [stage1] loss={loss1:.5f} parts={ {k: round(v, 4) for k, v in p1.items()} }", flush=True)
        n_conv = C.convert_to_qat(model)
        opt_qat = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.25, weight_decay=1e-4)
        loss2, p2 = _run_epoch(model, train_loader, opt_qat, device, 0.5, False, max_steps=n2)
        print(f"  [stage2-qat({n_conv})] loss={loss2:.5f} parts={ {k: round(v, 4) for k, v in p2.items()} }", flush=True)
        best_metrics = evaluate_bird(model, val_loader, device, conf_thr=0.20)
        torch.save({"model": model.state_dict(), "variant": "bird_0x20", "metrics": best_metrics}, best_qat_path)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)
        best_score = -1.0
        print(f"[stage1] FP32 + PAF aux, {args.epochs} epochs, bs={bs}, amp={args.amp}", flush=True)
        for ep in range(1, args.epochs + 1):
            train_ds.epoch = ep
            # 2-epoch linear warmup
            if ep <= 2:
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * (ep / 2.0)
            t0 = time.time()
            loss_ep, parts = _run_epoch(model, train_loader, opt, device, 0.5, args.amp)
            if ep >= 2:
                sched.step()
            cur_lr = opt.param_groups[0]["lr"]
            print(f"  [s1 ep {ep:02d}/{args.epochs}] loss={loss_ep:.4f} lr={cur_lr:.2e} "
                  f"h1={parts.get('head1_obj',0):.3f}/{parts.get('head1_cls',0):.3f}/{parts.get('head1_box',0):.3f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if ep % args.eval_every == 0 or ep == args.epochs:
                vm = evaluate_bird(model, val_loader, device, conf_thr=0.25)
                print(f"    [val] score={vm['score']:.4f} eye={vm['eye_recall_15px']*100:.1f}% "
                      f"(med={vm['eye_med_px']:.2f}px) body@0.5={vm['body_recall_iou50']*100:.1f}% "
                      f"(mIoU={vm['body_mean_iou']:.3f}) kp={vm['kp_recall_15px']*100:.1f}%", flush=True)
                if vm["score"] >= best_score:
                    best_score = vm["score"]
                    best_metrics = vm
                    torch.save({"model": model.state_dict(), "variant": "bird_0x20",
                                "epoch": ep, "metrics": vm}, best_fp32_path)
                    print(f"    [save] new best FP32 -> {best_fp32_path} (score={best_score:.4f})", flush=True)

        if best_fp32_path.exists():
            ck = torch.load(best_fp32_path, map_location=device)
            model.load_state_dict(ck["model"])
            print(f"[stage2] loaded best FP32 checkpoint (score={best_score:.4f})", flush=True)

        n_conv = C.convert_to_qat(model)
        qat_lr = args.lr * 0.2
        opt_qat = torch.optim.AdamW(model.parameters(), lr=qat_lr, weight_decay=1e-4)
        sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=max(1, args.qat_epochs), eta_min=qat_lr * 0.05)
        best_qat_score = -1.0
        print(f"[stage2] INT16 QAT ({n_conv} convs), {args.qat_epochs} epochs, lr={qat_lr:.2e}", flush=True)
        for ep in range(1, args.qat_epochs + 1):
            train_ds.epoch = args.epochs + ep
            t0 = time.time()
            loss_ep, parts = _run_epoch(model, train_loader, opt_qat, device, 0.3, False)
            sched_qat.step()
            print(f"  [qat ep {ep:02d}/{args.qat_epochs}] loss={loss_ep:.4f} lr={opt_qat.param_groups[0]['lr']:.2e} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            if ep % max(1, min(args.eval_every, 2)) == 0 or ep == args.qat_epochs:
                vm = evaluate_bird(model, val_loader, device, conf_thr=0.25)
                print(f"    [val-qat] score={vm['score']:.4f} eye={vm['eye_recall_15px']*100:.1f}% "
                      f"(med={vm['eye_med_px']:.2f}px) body@0.5={vm['body_recall_iou50']*100:.1f}% "
                      f"(mIoU={vm['body_mean_iou']:.3f}) kp={vm['kp_recall_15px']*100:.1f}%", flush=True)
                if vm["score"] >= best_qat_score:
                    best_qat_score = vm["score"]
                    best_metrics = vm
                    torch.save({"model": model.state_dict(), "variant": "bird_0x20",
                                "epoch": ep, "metrics": vm}, best_qat_path)
                    print(f"    [save] new best QAT -> {best_qat_path} (score={best_qat_score:.4f})", flush=True)
        if best_qat_path.exists():
            ck = torch.load(best_qat_path, map_location=device)
            model.load_state_dict(ck["model"])

    # Calibration batch from held-out validation samples
    n_cal = 2 if args.smoke else min(16, len(val_ds))
    calib = torch.stack([val_ds[i]["image"] for i in range(n_cal)], dim=0)

    out = Path(args.out) if args.out else (
        C.SMOKE_EXPORT_DIR / "bird_skeleton_0x20.bin" if args.smoke
        else C.EXPORT_DIR / "bird_skeleton_0x20.bin")
    info = C.export_and_verify(model, "bird_0x20", out, [calib], metrics=best_metrics)
    print(f"[done] elapsed={time.time()-t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
