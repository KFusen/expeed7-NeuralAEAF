#!/usr/bin/env python3
"""
train_people_skeleton_v3.py -- People 0x1F v3: ConvNeXt-FPN teacher -> 5-branch ACB-RepVGG
student (KD + EMA + 2 mining rounds) on COCO + CrowdHuman + WiderFace -> fold -> INT16 range
alignment -> QAT -> export.

Run pseudo_label_people_yolo11x.py first.

Smoke:  python train_people_skeleton_v3.py --smoke --steps 2
Full:   python train_people_skeleton_v3.py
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
from functools import partial                                    # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Dict, List, Optional, Tuple              # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
import repvgg_kd as R                                            # noqa: E402
import train_people_skeleton_v2 as V2                            # noqa: E402
from yuv420_augment import (                                     # noqa: E402
    augment_sample, bark_strip_occlusion, random_horizontal_flip, random_scale_crop_shift,
)

VARIANT = "people_0x1f"
CLS_WEIGHTS = (1.35, 1.35, 1.15, 1.15, 1.15, 1.20, 1.20, 1.15, 1.15, 1.45)
PILLAR_TONES = ((128, 128, 130), (188, 172, 146), (72, 72, 74), (112, 82, 56), (164, 160, 152))
# (json file name, oversampling factor)
EXTRA_SETS = (("crowdhuman_yolo11x_v3.json", 2.0), ("widerface_yolo11x_v3.json", 1.5))
_V2_HEAD_BOX = V2._derive_head_box


def _derive_head_box_v3(kps9: np.ndarray, vis9: np.ndarray, person_bbox=None,
                        img_w: Optional[float] = None, img_h: Optional[float] = None,
                        ) -> Tuple[float, float, float, float]:
    """v2 synthesis, with a tighter pure back-view box kept below the person bbox top."""
    pure_back = not (vis9[:5] > 0.5).any() and vis9[5] > 0.5 and vis9[6] > 0.5
    if not pure_back:
        return _V2_HEAD_BOX(kps9, vis9, person_bbox, img_w, img_h)
    x0, _, side, _ = _V2_HEAD_BOX(kps9, vis9, person_bbox, img_w, img_h)
    cy = min(float(kps9[5][1]), float(kps9[6][1])) - 0.45 * side
    if person_bbox is not None:
        cy = max(cy, float(person_bbox[1]) + 0.5 * side)
    y0 = cy - 0.5 * side
    if img_h is not None:
        y0 = float(np.clip(y0, 0.0, max(float(img_h) - side, 0.0)))
    return (x0, y0, side, side)


def _paint_pillar(img: np.ndarray, strips, rng: np.random.Generator) -> np.ndarray:
    """Repaint occluder strips as concrete / stone / wood pillars with edge highlights."""
    out = img.copy()
    h, w = out.shape[:2]
    for a, b in strips:
        a, b = max(int(a), 0), min(int(math.ceil(b)), w)
        if b - a < 2:
            continue
        tone = np.asarray(PILLAR_TONES[int(rng.integers(len(PILLAR_TONES)))], np.float32)
        tex = (tone + rng.normal(0.0, 7.0, (1, b - a, 1)) + rng.normal(0.0, 5.0, (h, 1, 1))
               + rng.normal(0.0, 6.0, (h, b - a, 1))).astype(np.float32)
        edge = max(1, (b - a) // 10)
        light, dark = (slice(0, edge), slice(b - a - edge, b - a))
        if rng.random() < 0.5:
            light, dark = dark, light
        tex[:, light] += 35.0
        tex[:, dark] -= 30.0
        out[:, a:b] = np.clip(tex, 0, 255).astype(np.uint8)
    return out


def _person_from_head(boxes: np.ndarray, img_w: float, img_h: float) -> np.ndarray:
    """Rough upper-body box under each head, for sources without a person box."""
    out = np.zeros_like(boxes)
    for i, (x, y, w, h) in enumerate(boxes):
        x1, y1 = max(x + 0.5 * w - 1.75 * w, 0.0), max(y + 0.5 * h, 0.0)
        x2, y2 = min(x + 0.5 * w + 1.75 * w, img_w), min(y + 4.5 * h, img_h)
        out[i] = (x1, y1, max(x2 - x1, 0.0), max(y2 - y1, 0.0))
    return out


def build_ignore_masks(vis: np.ndarray, heads: np.ndarray, persons: np.ndarray,
                       W: int = 384, H: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(9,16,24)`` and ``(9,8,12)`` masks of unlabelled keypoint classes.

    A missing face class (0..4) is ignored inside the head box grown by 15%; a
    missing shoulder / elbow class (5..8) is ignored inside the person box.
    """
    masks = []
    for stride in (16, 32):
        mask = np.zeros((9, H // stride, W // stride), np.float32)
        for i in range(vis.shape[0]):
            for j in range(9):
                if vis[i, j] > 0.5:
                    continue
                x, y, w, h = (float(v) for v in (heads[i] if j < 5 else persons[i]))
                if w < 2.0 or h < 2.0:
                    continue
                grow = 0.075 if j < 5 else 0.0            # per side
                x1, x2 = max(x - grow * w, 0.0), min(x + (1 + grow) * w, float(W))
                y1, y2 = max(y - grow * h, 0.0), min(y + (1 + grow) * h, float(H))
                if x2 > x1 and y2 > y1:
                    mask[j, int(y1 // stride): int(math.ceil(y2 / stride)),
                         int(x1 // stride): int(math.ceil(x2 / stride))] = 1.0
        masks.append(torch.from_numpy(mask))
    return masks[0], masks[1]


class COCOPeopleV3Dataset(V2.COCOPeopleV2Dataset):
    """COCO (v2 index/negatives, v3 back-view boxes) + pseudo-labelled extra sets."""

    def __init__(self, extra_json: Tuple[Tuple[Path, float], ...] = (),
                 extra_limit: Optional[int] = None, **kwargs: Any):
        V2._derive_head_box = _derive_head_box_v3      # only while the index is built
        try:
            super().__init__(**kwargs)
        finally:
            V2._derive_head_box = _V2_HEAD_BOX
        self.n_complete = len(self.items)      # items past this have partial (pseudo) keypoints
        self.person_boxes: Dict[int, np.ndarray] = {}
        for path, factor in extra_json:
            self._add_extra(path, factor, extra_limit)
        self.base_neg_coco: List[Path] = list(self.neg_coco_paths)
        self.hard_negs: set = set()

    def _add_extra(self, json_path: Path, factor: float, limit: Optional[int]) -> None:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        start = len(self.items)
        for rec in data["images"][:limit]:
            kps = np.asarray([p["kps"] for p in rec["persons"]], dtype=np.float64)
            boxes = np.asarray([p["hbox"] for p in rec["persons"]], dtype=np.float64)
            persons = _person_from_head(boxes, rec["width"], rec["height"])
            for i, p in enumerate(rec["persons"]):
                if "fbox" in p:                  # CrowdHuman full-body box
                    persons[i] = p["fbox"]
            self.person_boxes[len(self.items)] = persons
            self.items.append((Path(rec["path"]), rec["width"], rec["height"],
                               kps[..., :2].copy(), (kps[..., 2] >= 0.40).astype(np.float64), boxes))
            self.hard.append(False)
        ids = list(range(start, len(self.items)))
        whole = int(factor)
        frac = factor - whole
        self.index += ids * whole + ids[: int(round(len(ids) * frac))]
        print(f"[data:extra] {data['source']} imgs={len(ids)} x{factor}", flush=True)

    def add_hard_negatives(self, paths: List[Path], weight: int = 4) -> None:
        """Accumulate mined paths so each appears ``weight`` times in the COCO pool."""
        self.hard_negs.update(paths)
        self.neg_coco_paths = self.base_neg_coco + [
            p for p in self.base_neg_coco if p in self.hard_negs] * (weight - 1)

    def __getitem__(self, key) -> Dict[str, Any]:
        epoch, idx = key if isinstance(key, tuple) else (self.epoch, key)
        rng = np.random.default_rng(self.seed * 100057 + epoch * 999979 + idx)
        W, H = self.size
        r = float(rng.random())
        neg_path: Optional[Path] = None
        if r < self.neg_coco_prob:
            neg_path = self.neg_coco_paths[int(rng.integers(len(self.neg_coco_paths)))]
        elif r < self.neg_coco_prob + self.neg_tree_prob:
            neg_path = self.cub_bg_paths[int(rng.integers(len(self.cub_bg_paths)))]
        use_neg = neg_path is not None
        partial_kp = False
        if use_neg:
            img = V2._load_rgb(neg_path)
            kps = np.zeros((0, 9, 2))
            vis = np.zeros((0, 9))
            boxes = np.zeros((0, 4))
        else:
            item_i = self.index[idx]
            path, _, _, kps0, vis0, hb0 = self.items[item_i]
            img = V2._load_rgb(path)
            kps, vis, boxes = kps0.copy(), vis0.copy(), hb0.copy()
            partial_kp = item_i >= self.n_complete
        n_inst = len(boxes)
        if partial_kp:      # person boxes ride along through crop and flip
            boxes = np.concatenate([boxes, self.person_boxes[item_i]], axis=0)

        img, kps, vis, boxes, _ = random_scale_crop_shift(
            img, kps, vis, boxes, out_size=(W, H),
            scale_range=(0.6, 1.2) if use_neg else (0.70, 1.30),
            distant_prob=0.0 if use_neg else 0.22, distant_scale=(0.35, 0.72), rng=rng)
        img, kps, vis, boxes, _ = random_horizontal_flip(
            img, kps, vis, boxes, flip_pairs=C.PEOPLE_FLIP_PAIRS, rng=rng, p=0.5)
        assert len(boxes) == n_inst * (2 if partial_kp else 1), "augmentation changed box count"
        person_boxes = boxes[n_inst:]
        boxes = boxes[:n_inst]

        eyes = [j for j in (0, 1) if (vis[:, j] > 0.5).any()]
        pillar = not use_neg and bool(eyes) and rng.random() < 0.35
        if pillar:
            force = int(eyes[int(rng.integers(len(eyes)))])
            img, kps, vis, strips = bark_strip_occlusion(
                img, kps, vis, rng=rng, n_strips=1, width_range=(0.08, 0.20),
                protect=(1 - force, 2, 5, 6), force_occlude=force)
            if rng.random() < 0.7:
                img = _paint_pillar(img, strips, rng)
            img, kps, vis, _ = augment_sample(img, kps, vis, rng=rng, enable_bark=False)
        else:
            img, kps, vis, _ = augment_sample(
                img, kps, vis, rng=rng, enable_bark=not use_neg, bark_prob=0.25,
                protect=(2, 5, 6))

        t = V2._encode_people_instances(kps, vis, boxes, self.spec, W, H)
        if partial_kp:
            ig1, ig2 = build_ignore_masks(vis, boxes, person_boxes, W, H)
        else:       # complete COCO GT and pure negatives: full supervision
            ig1, ig2 = torch.zeros(9, 16, 24), torch.zeros(9, 8, 12)
        k_eval = np.zeros((9, 2), np.float32)
        v_eval = np.zeros(9, np.float32)
        hb_eval = np.zeros(4, np.float32)
        if kps.shape[0]:
            i = int(np.argmax(boxes[:, 2] * boxes[:, 3]))
            k_eval, v_eval, hb_eval = (kps[i].astype(np.float32), vis[i].astype(np.float32),
                                       boxes[i].astype(np.float32))
        return {
            "image": torch.from_numpy(V2._fast_to_np2k_input(img)),
            "t1": t["t1"], "t2": t["t2"], "ig1": ig1, "ig2": ig2,
            "paf1": C.build_paf_multi(kps, vis, C.PEOPLE_LIMBS, 10, 16, 24, 16.0),
            "paf2": C.build_paf_multi(kps, vis, C.PEOPLE_LIMBS, 10, 8, 12, 32.0),
            "kps": torch.from_numpy(k_eval), "vis": torch.from_numpy(v_eval),
            "head_box": torch.from_numpy(hb_eval),
            "is_neg": torch.tensor(float(use_neg), dtype=torch.float32),
        }


def resolve_extra_sets(smoke: bool) -> Tuple[Tuple[Path, float], ...]:
    """Smoke prefers the smoke JSONs and skips missing ones; full runs require both."""
    out = []
    for name, factor in EXTRA_SETS:
        full = C.WORKSPACE / "datasets" / name
        choices = [C.SMOKE_EXPORT_DIR / name, full] if smoke else [full]
        found = next((p for p in choices if p.is_file()), None)
        if found is not None:
            out.append((found, factor))
        elif not smoke:
            raise SystemExit(f"missing {full}; run pseudo_label_people_yolo11x.py first")
        else:
            print(f"[data] skipping {name} (not found)", flush=True)
    return tuple(out)


@torch.no_grad()
def bark_stress(model, val_ds, device: torch.device, n: int = 50,
                conf: float = 0.25) -> Dict[str, float]:
    """Deterministic seed-2026 protocol of ``eval_people_v2_qdata.py`` (FP32 model)."""
    spec = C.p2q.VARIANTS[VARIANT]
    model.eval()
    rng = np.random.default_rng(2026)
    ok = total = occ_fp = occ_total = 0
    for idx in range(min(len(val_ds), n)):
        item = val_ds[idx]
        v9 = item["vis"].numpy().astype(np.float64)
        if v9[0] < 0.5 or v9[1] < 0.5:
            continue
        bgr = item["image"].numpy().transpose(1, 2, 0)
        rgb = np.clip(np.rint(bgr[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)
        img, k_occ, v_occ, strips = bark_strip_occlusion(
            rgb, item["kps"].numpy().astype(np.float64), v9, rng=rng, n_strips=1,
            force_occlude=0, protect=(1, 2, 5, 6))
        out = model(torch.from_numpy(V2._fast_to_np2k_input(img)).unsqueeze(0).to(device))
        dets = C.decode_skeleton_boxes(out["head1"][0].float().cpu().numpy(),
                                       out["head2"][0].float().cpu().numpy(), spec, conf_thr=conf)
        eye = dets[0] + dets[1]
        total += 1
        ex, ey = float(k_occ[1, 0]), float(k_occ[1, 1])
        ok += int(any(math.hypot(d[1] - ex, d[2] - ey) < 15.0 for d in eye))
        if v_occ[0] < 0.5 and strips:
            occ_total += 1
            a, b = strips[0]
            occ_fp += int(any(a <= d[1] < b for d in eye))
    return {"bark_n": total,
            "bark_visible_eye_recall": round(ok / max(total, 1), 4),
            "bark_occluded_eye_fp": round(occ_fp / max(occ_total, 1), 4)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--teacher-epochs", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qat-epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--teacher-batch-size", type=int, default=32)
    ap.add_argument("--skip-teacher-if-exists", action="store_true",
                    help="reuse the best teacher checkpoint as-is when present")
    ap.add_argument("--resume-student", nargs="?", const="auto", default=None,
                    help="checkpoint path; no value = this script's student_last.pt")
    ap.add_argument("--teacher-epoch-samples", type=int, default=45000, help="0 = full dataset")
    ap.add_argument("--epoch-samples", type=int, default=40000, help="0 = full dataset")
    ap.add_argument("--mine-epochs", default="25,45")
    ap.add_argument("--teacher-lr", type=float, default=4e-4)
    ap.add_argument("--lr", type=float, default=9e-4)
    ap.add_argument("--qat-lr", type=float, default=1.5e-4)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--val-samples", type=int, default=400)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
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
    t_epochs = 1 if smoke else args.teacher_epochs
    s_epochs = 2 if smoke else args.epochs
    q_epochs = 1 if smoke else args.qat_epochs
    mine_epochs = [1, 2] if smoke else R.parse_epochs(args.mine_epochs)
    spec = C.p2q.VARIANTS[VARIANT]
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    teacher_path = C.RUN_DIR / ("people_v3_teacher_smoke.pt" if smoke else "people_v3_teacher_best.pt")
    rep_path = C.RUN_DIR / ("people_v3_rep_smoke.pt" if smoke else "people_v3_rep_best.pt")
    qat_path = C.RUN_DIR / ("people_v3_qat_smoke.pt" if smoke else "people_v3_qat_best.pt")
    last_path = C.RUN_DIR / ("people_v3_student_last_smoke.pt" if smoke
                             else "people_v3_student_last.pt")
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
        (C.SMOKE_EXPORT_DIR if smoke else C.EXPORT_DIR) / "people_skeleton_0x1f_v3.bin")
    if out.name in ("people_skeleton_0x1f.bin", "people_skeleton_0x1f_v2.bin"):
        raise SystemExit(f"refusing to write an older export name: {out}")
    t_start = time.time()

    # ---- data: v2 val split and GT, unchanged, for comparable selection ----
    train_ds = COCOPeopleV3Dataset(extra_json=resolve_extra_sets(smoke),
                                   extra_limit=(16 if smoke else None),
                                   split="train", augment=True,
                                   max_samples=(16 if smoke else None), seed=args.seed)
    val_ds = V2.COCOPeopleV2Dataset(split="val", augment=False,
                                    max_samples=(8 if smoke else args.val_samples), seed=args.seed)
    val_loader = C.make_loader(val_ds, batch_size=bs, shuffle=False)
    neg_coco = V2._even_subset(val_ds.neg_coco_paths, 4 if smoke else 300)
    neg_tree = V2._even_subset(val_ds.cub_bg_paths, 4 if smoke else 200)
    assert not (set(neg_tree) & set(train_ds.cub_bg_train)), "val tree negatives leak into train"
    neg_coco_loader = C.make_loader(V2.NegImageDataset(neg_coco), batch_size=bs, shuffle=False)
    neg_tree_loader = C.make_loader(V2.NegImageDataset(neg_tree), batch_size=bs, shuffle=False)

    def make_loader(batch: int, epoch_samples: int):
        return R.make_epoch_loader(train_ds, batch, nw, drop_last=not smoke,
                                   epoch_samples=(0 if smoke else epoch_samples), seed=args.seed)

    loss_fn = partial(R.compute_loss_v3, n_classes=spec.n_classes, spec=spec, box_cls_id=9,
                      cls_weights=CLS_WEIGHTS, paf_weight=0.5)
    qat_loss_fn = partial(loss_fn, paf_weight=0.3)

    def eval_fn(model) -> Dict[str, Any]:
        vm = V2.evaluate_people_v2(model, val_loader, neg_coco_loader, neg_tree_loader,
                                   device, conf_thr=0.25)
        vm.update(bark_stress(model, val_ds, device))
        vm["score"] = round(vm["score"] + 0.10 * vm["bark_visible_eye_recall"]
                            - 0.05 * vm["bark_occluded_eye_fp"], 4)
        return vm

    # ---- stage 0: teacher ----
    teacher = R.FPNTeacherNet(VARIANT, backbone="convnext_small")
    if teacher_ckpt is not None:
        R.load_model_ckpt(teacher, teacher_ckpt)
        teacher.to(device).eval().requires_grad_(False)
        print(f"[teacher] loaded {teacher_ckpt}", flush=True)
    else:
        teacher_loader = make_loader(teacher_bs, args.teacher_epoch_samples)
        R.train_teacher(teacher, teacher_loader, loss_fn, eval_fn, device, epochs=t_epochs,
                        lr=args.teacher_lr, use_amp=args.amp, best_path=teacher_path,
                        eval_every=args.eval_every, max_steps=max_steps, auto_resume=not smoke)
        del teacher_loader

    # ---- stage 1: RepVGG student + KD + EMA + mining ----
    student = R.RepZ8SkeletonNet(VARIANT, use_paf_aux=True, kd_dim=teacher.fpn_dim)
    v2_best = C.RUN_DIR / "people_v2_best.pt"
    if v2_best.exists():
        student.load_from_z8net(v2_best)
        print(f"[warm-start] {v2_best}", flush=True)
    else:
        base = C.p2q.Z8SkeletonNet(VARIANT, use_paf_aux=True)
        C.init_backbone_from_stock(base, VARIANT)
        student.load_from_z8net_state(base.state_dict())
        print(f"[warm-start] {v2_best} missing; stock backbone", flush=True)

    def after_epoch(ep: int, ema: R.ModelEMA):
        if ep not in mine_epochs:
            return None
        hard, quantiles = R.mine_hard_negatives(
            ema.module, train_ds.base_neg_coco, device, max_scan=16 if smoke else 6000,
            top_k=8 if smoke else 1000, batch_size=bs, num_workers=nw, seed=args.seed + ep)
        train_ds.add_hard_negatives(hard, weight=4)
        name = "people_v3_hard_neg_smoke" if smoke else "people_v3_hard_neg"
        (C.RUN_DIR / f"{name}_ep{ep}.json").write_text(
            json.dumps({"quantiles": quantiles, "paths": [str(p) for p in hard]}), encoding="utf-8")
        return make_loader(bs, args.epoch_samples)      # fresh workers see the new pool

    loader = R.train_student(student, teacher, make_loader(bs, args.epoch_samples), loss_fn,
                             eval_fn, device, epochs=s_epochs, lr=args.lr, use_amp=args.amp,
                             best_path=rep_path, eval_every=args.eval_every,
                             max_steps=max_steps, warmup=3, after_epoch=after_epoch,
                             last_path=last_path, resume_path=resume_student, hnm_ds=train_ds)

    # ---- stage 2: fold + align + QAT + export ----
    R.load_model_ckpt(student, rep_path)
    deploy = student.to_deploy_z8net(verify_tol=1e-4)
    R.align_int16_dynamic_range(deploy, loader, device, n_batches=2 if smoke else 16)
    metrics = R.train_qat(deploy, teacher, loader, qat_loss_fn, eval_fn, device, epochs=q_epochs,
                          lr=args.qat_lr, best_path=qat_path, epoch_offset=s_epochs,
                          max_steps=max_steps)

    n_pos = 1 if smoke else min(12, len(val_ds))
    cal = [val_ds[int(i * len(val_ds) / n_pos)]["image"] for i in range(n_pos)]
    neg_cal = V2.NegImageDataset(V2._even_subset(neg_coco, 1 if smoke else 4))
    cal += [neg_cal[i]["image"] for i in range(len(neg_cal))]
    info = C.export_and_verify(deploy, VARIANT, out, [torch.stack(cal)], metrics=metrics)
    print(f"[done] elapsed={time.time()-t_start:.1f}s export={info['path']} "
          f"size={info['size']:,} B checks={info['checks']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
