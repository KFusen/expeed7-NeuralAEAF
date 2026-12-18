#!/usr/bin/env python3
"""Short cosine polish + QAT re-export of Bird v4 Student on the 881 real
acrobatic / upside-down / sleeping-crane / flamingo / owl / eagle photos
(4-rotation Teacher verified) + self-feather beak/half-face occlusion aug.

Warm-starts from runs/bird_v4_rep_best.pt and exports a separate candidate
exports/bird_skeleton_0x20_v4_acro.bin so we can run an exact INT16 A/B
against bird_skeleton_0x20_v4.bin before picking the shipping weights.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import List

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "cuda"))
os.environ.setdefault("TEMP", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "tmp"))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C
import train_bird_skeleton_v2 as V2
import train_bird_skeleton_v4 as T
from train_people_skeleton_v2 import _even_subset, _fast_to_np2k_input

R = T.R
ACRO_JSON = Path(os.environ.get("Z8_TRAIN_ROOT", ".")) / "datasets" / "acrobatic_birds" / "manifest_v4_4rot.json"


def self_feather_beak_occlusion(img: np.ndarray, pts: np.ndarray, vis: np.ndarray,
                                boxes: np.ndarray, rng: np.random.Generator):
    """Simulate a sleeping crane / preening bird tucking its beak & half-face
    into its own wing/back feathers by sampling blurred feather color from the
    bird's own body box and placing a soft feather blob across the beak/face.
    """
    cand = [i for i in range(len(boxes))
            if boxes[i, 2] > 20 and boxes[i, 3] > 20 and vis[i, T.BEAK] > 0.5]
    if not cand:
        return img, vis, np.zeros((0, 2))
    base = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    for i in cand:
        if rng.random() > 0.75:
            continue
        x, y, bw, bh = boxes[i]
        # Sample body/wing feather color from interior of body box
        sx = int(np.clip(x + rng.uniform(0.25, 0.75) * bw, 0, img.shape[1] - 1))
        sy = int(np.clip(y + rng.uniform(0.30, 0.75) * bh, 0, img.shape[0] - 1))
        patch = img[max(0, sy - 4):sy + 5, max(0, sx - 4):sx + 5]
        col = np.clip(patch.mean(axis=(0, 1)) + rng.normal(0, 10, 3), 0, 255).astype(int)

        size = math.sqrt(bw * bh)
        major = max(7.0, size * rng.uniform(0.11, 0.24))
        minor = max(4.0, major * rng.uniform(0.40, 0.80))
        centre = pts[i, T.BEAK] + rng.normal(0, 3.5, 2)
        a = rng.uniform(0, math.pi)
        e = T._ellipse(np.array([-major, -minor, 2 * major, 2 * minor]), 24)
        e = e @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + centre
        blob = Image.new("RGBA", base.size, (0, 0, 0, 0))
        ImageDraw.Draw(blob).polygon([tuple(p) for p in e.tolist()],
                                     fill=(*col.tolist(), int(rng.integers(220, 256))))
        layer = Image.alpha_composite(
            layer, blob.filter(ImageFilter.GaussianBlur(float(rng.uniform(1.2, 3.5)))))

    alpha = np.asarray(layer)[..., 3] / 255.0
    new_vis, hidden = vis.copy(), []
    for i in range(len(vis)):
        had_eye_or_crown = bool((vis[i, [T.L_EYE, T.R_EYE, T.CROWN, T.NAPE, T.FOREHEAD]] > 0.5).any())
        for j in range(T.N_PTS):
            if vis[i, j] > 0.5:
                px = int(np.clip(pts[i, j, 0], 0, img.shape[1] - 1))
                py = int(np.clip(pts[i, j, 1], 0, img.shape[0] - 1))
                if alpha[py, px] > 0.72:
                    new_vis[i, j] = 0.0
                    if j in T.HEAD_PTS:
                        hidden.append(pts[i, j])
        # Always preserve at least eye or crown/nape so the head remains learnable
        if had_eye_or_crown and not (new_vis[i, [T.L_EYE, T.R_EYE, T.CROWN, T.NAPE, T.FOREHEAD]] > 0.5).any():
            return img, vis, np.zeros((0, 2))
    out = np.asarray(Image.alpha_composite(base, layer).convert("RGB"), dtype=np.uint8).copy()
    return out, new_vis, np.asarray(hidden).reshape(-1, 2)


class AcroBirdV4Dataset(T.BirdV4Dataset):
    """BirdV4Dataset with stronger upside-down rotation (32%) + self-feather
    beak/half-face occlusion (18%) for sleeping cranes & inverted birds.
    """

    def __getitem__(self, idx: int):
        item = super().__getitem__(idx)
        return item

    def _pos(self, s: T.Sample, rng: np.random.Generator):
        with Image.open(s.path) as im:
            ow, oh = im.size
            img = np.asarray(im.convert("RGB").resize((T.W, T.H), Image.BILINEAR), dtype=np.uint8)
        sx, sy = T.W / ow, T.H / oh
        pts, vis = s.pts * (sx, sy), s.vis.copy()
        boxes = s.boxes * (sx, sy, sx, sy)
        hboxes = (s.hboxes * (sx, sy, sx, sy) if s.hboxes is not None else None)
        img, pts, vis, boxes = T.random_scale_crop_shift(img, pts, vis, boxes, rng)
        if rng.random() < 0.5:
            img, pts, vis, boxes = T.random_horizontal_flip(img, pts, vis, boxes)
        if rng.random() < 0.26:
            angle = float(rng.uniform(70, 180)) * (1 if rng.random() < 0.5 else -1)
            img, pts, vis, boxes = T.rotate_fit(img, pts, vis, boxes, angle)
            boxes = T.grow_boxes(boxes, pts, vis)
            hboxes = None
        img = T.augment_sample(img, rng)
        ig_head = np.zeros((0, 2))
        if rng.random() < 0.22:
            img, vis, h1 = T.foliage_occlusion(img, pts, vis, boxes, rng)
            if len(h1):
                ig_head = np.concatenate([ig_head, h1], axis=0)
        if rng.random() < 0.18:
            img, vis, h2 = self_feather_beak_occlusion(img, pts, vis, boxes, rng)
            if len(h2):
                ig_head = np.concatenate([ig_head, h2], axis=0)
        if hboxes is None:
            hboxes = np.stack([T.derive_head_box(pts[i], vis[i], boxes[i]) for i in range(len(pts))])
        ig_legs = (np.concatenate([T.legs_ignore_points(b) for b in boxes], axis=0)
                   if (not s.human and (vis[:, list(T.LEGS)] > 0.5).sum() == 0)
                   else np.zeros((0, 2)))
        t = T.encode_v4(pts, vis, boxes, hboxes, s.human, ig_head, ig_legs, self.spec)
        t["image"] = torch.from_numpy(_fast_to_np2k_input(img))
        t["is_neg"] = torch.tensor(0.0)
        return t


def load_acro_samples() -> List[T.Sample]:
    d = json.loads(ACRO_JSON.read_text(encoding="utf-8"))
    out: List[T.Sample] = []
    for r in d["samples"]:
        p = Path(r["path"])
        if not p.is_file():
            continue
        pts = np.asarray(r["pts"], dtype=np.float32)
        vis = np.asarray(r["vis"], dtype=np.float32)
        boxes = np.asarray(r["boxes"], dtype=np.float32)
        hb = np.asarray(r["hboxes"], dtype=np.float32)
        hboxes = hb if (hb.shape[0] == boxes.shape[0] and (hb[:, 2] > 4).any()) else None
        s = T.Sample(str(p), pts, vis, boxes, human=False, hboxes=hboxes)
        # Upsample acrobatic + inverted + sleeping-crane/owl/eagle real photos
        mult = 8 if r.get("inverted") else 5
        for _ in range(mult):
            out.append(s)
    print(f"[acro] unique={len(d['samples'])} inverted={d['inverted_count']} upsampled={len(out)}", flush=True)
    return out


def main() -> int:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = C.p2q.VARIANTS[T.VARIANT]
    T.install_hooks()

    teacher_path = C.RUN_DIR / "bird_v4_teacher_best.pt"
    base_rep_path = C.RUN_DIR / "bird_v4_rep_best.pt"
    acro_rep_path = C.RUN_DIR / "bird_v4_acro_rep_best.pt"
    acro_qat_path = C.RUN_DIR / "bird_v4_acro_qat_best.pt"
    out_bin = C.EXPORT_DIR / "bird_skeleton_0x20_v4_acro.bin"

    teacher = R.FPNTeacherNet(T.VARIANT, backbone="convnext_small", pretrained=False)
    R.load_model_ckpt(teacher, teacher_path)
    teacher.to(device).eval().requires_grad_(False)

    cub = T.load_cub("train")
    nab_train, nab_test = T.load_nabirds15()
    neg_coco_train, wild_records = V2.load_coco_bird_index("train")
    neg_coco_val, _ = V2.load_coco_bird_index("val")
    neg_bird_train, neg_bird_val, _ = V2.bird_negative_splits()
    wild_dir = C.COCO_DIR / "images" / "train2017"
    manifest = C.WORKSPACE / "datasets" / "z8_real_birds" / "manifest.json"
    z8_out = C.WORKSPACE / "datasets" / "z8_real_birds" / "manifest_v4.json"
    coco_out = C.WORKSPACE / "datasets" / "coco_bird_pseudo_v4.json"
    real = T.pseudo_real_z8(teacher, manifest, z8_out, None, device, 32, 6)
    wild = T.pseudo_coco(teacher, wild_records, wild_dir, coco_out, device, 32, 6)
    if nab_train:
        T.harvest_nabirds_legs(teacher, nab_train, device, 32, 6)
    acro = load_acro_samples()

    cub_val = T.EvalSet(T.load_cub("test", 500)[:500])
    val_loaders = {
        "cub": C.make_loader(cub_val, batch_size=32, shuffle=False),
        "nabirds": C.make_loader(T.EvalSet(V2.nabirds_eval_split(nab_test, 500, final=False)),
                                 batch_size=32, shuffle=False),
    }
    sel_coco = _even_subset(neg_coco_val[0::2], 300)
    neg_coco_loader = C.make_loader(T.NegImageDataset(sel_coco), batch_size=32, shuffle=False)
    neg_bird_loader = C.make_loader(T.NegImageDataset(neg_bird_val), batch_size=32, shuffle=False)

    def eval_fn(model):
        return T.evaluate_v4(model, val_loaders, neg_coco_loader, neg_bird_loader, device)

    # Upsample real Z8 photos 4x alongside acrobatic/specialty birds so upright
    # Z8 bird photography (eval_real_z8) improves alongside inverted birds!
    train_ds = AcroBirdV4Dataset(cub + nab_train + (real * 4) + wild + acro,
                                 neg_coco_train, neg_bird_train, seed=777)
    # Reuse latest mined hard negatives & offenders from main Bird v4 run if present
    for ep in (24, 12):
        mf = C.RUN_DIR / f"bird_v4_mine_ep{ep}.json"
        if mf.is_file():
            md = json.loads(mf.read_text(encoding="utf-8"))
            if md.get("offenders"):
                train_ds.add_offenders(md["offenders"])
            break

    student = T.RepBirdV4Net(T.VARIANT, kd_dim=teacher.fpn_dim)
    R.load_model_ckpt(student, base_rep_path)
    print(f"[polish] warm-started from {base_rep_path}", flush=True)

    loader = R.make_epoch_loader(train_ds, 32, 6, drop_last=True, epoch_samples=20000, seed=777)
    loss_fn = T.make_loss(spec, 0.5, 2.0, 0.5)
    qat_loss_fn = T.make_loss(spec, 0.3, 2.0, 0.5)

    cosine = R._warm_cosine
    R._warm_cosine = partial(cosine, floor=0.05)
    loader = R.train_student(student, teacher, loader, loss_fn, eval_fn, device,
                             epochs=8, lr=1.5e-4, use_amp=True, best_path=acro_rep_path,
                             eval_every=2, warmup=1)
    R._warm_cosine = cosine

    R.load_model_ckpt(student, acro_rep_path)
    deploy = student.to_deploy_z8net(verify_tol=1e-4)
    R.align_int16_dynamic_range(deploy, loader, device, n_batches=16)
    metrics = R.train_qat(deploy, teacher, loader, qat_loss_fn, eval_fn, device,
                          epochs=6, lr=8e-5, best_path=acro_qat_path, epoch_offset=55)

    cal = [cub_val[i]["image"] for i in range(16)]
    neg_cal = T.NegImageDataset(sel_coco[:4])
    cal += [neg_cal[i]["image"] for i in range(len(neg_cal))]
    info = C.export_and_verify(deploy, T.VARIANT, out_bin, [torch.stack(cal)], metrics=metrics)
    schema_path = Path(info["schema_path"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["classes"] = {str(i): n for i, n in enumerate(T.CLASSES)}
    schema["schema_version"] = "bird_v4_acro"
    schema_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[polish-done] elapsed={time.time() - t0:.1f}s export={info['path']} size={info['size']:,} B", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
