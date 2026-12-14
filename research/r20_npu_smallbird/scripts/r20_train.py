#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage R20 targeted distant-small-bird QAT fine-tune of pcnnp_744.

Initialises from the shipped ``pcnnp744_s2b.bin`` body, trains the
differentiable grouped-conv mirror with:
  * exact CUB GT body/head/eye hard targets on 1%--6% frame-area birds
    (flying / flock / branch-occluded / canvas-shrink) plus normal-scale
    retention modes and hard negatives,
  * an S2b head-space retention anchor (masked so it never fights a GT
    positive cell),
  * straight-through f16 weight/activation QAT,
then repacks exact 1,543,726-byte bodies for periodic exact CUDA validation.

Mid-epoch bodies are saved so the 12/20/30% weight soups can be built from
several points along the trajectory.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))

import r20_common as C  # noqa: E402
import r20_exact as X  # noqa: E402
import r20_mirror as M  # noqa: E402
import r20_targets as T  # noqa: E402


def log(msg):
    print(msg, flush=True)


def load_split(split):
    root = C.CACHE / split
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    imgs = np.load(root / "images_u8.npy", mmap_mode="r")
    v2f = np.load(root / "v2_fine_f16.npy", mmap_mode="r")
    v2c = np.load(root / "v2_coarse_f16.npy", mmap_mode="r")
    s2f = np.load(root / "s2b_fine_f16.npy", mmap_mode="r")
    s2c = np.load(root / "s2b_coarse_f16.npy", mmap_mode="r")
    return meta, imgs, v2f, v2c, s2f, s2c


def inside(pt, box, pad=0.0):
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (box[0] - pad * w <= pt[0] <= box[2] + pad * w and
            box[1] - pad * h <= pt[1] <= box[3] + pad * h)


class R20TrainSet(torch.utils.data.Dataset):
    def __init__(self, split):
        self.meta, self.imgs, self.v2f, self.v2c, self.s2f, self.s2c = \
            load_split(split)

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        e = self.meta[i]
        img = np.asarray(self.imgs[i], np.uint8)
        chw = np.ascontiguousarray(img.transpose(2, 0, 1))
        tg = T.build_targets(list(e.get("objects") or []))
        out = {
            "image": torch.from_numpy(chw.astype(np.float32) / 256.0),
            "fine": {k: torch.from_numpy(v) for k, v in tg["fine"].items()},
            "coarse": {k: torch.from_numpy(v) for k, v in tg["coarse"].items()},
            "index": i,
        }
        out["s2b_fine"] = torch.from_numpy(np.asarray(self.s2f[i], np.float32))
        out["s2b_coarse"] = torch.from_numpy(np.asarray(self.s2c[i], np.float32))
        out["v2_fine"] = torch.from_numpy(np.asarray(self.v2f[i], np.float32))
        return out


def collate(items):
    out = {"image": torch.stack([x["image"] for x in items]),
           "index": [x["index"] for x in items]}
    for stage in ("fine", "coarse"):
        out[stage] = {k: torch.stack([x[stage][k] for x in items])
                      for k in items[0][stage]}
    for k in ("s2b_fine", "s2b_coarse", "v2_fine"):
        out[k] = torch.stack([x[k] for x in items])
    return out


# ---------------------------------------------------------------------------
def val_metrics(meta, records, kinds=None):
    n = len(meta)
    pts = 0.0
    n_pos = 0
    n_neg = 0
    neg_fp = 0
    per_kind = {}
    eye_hit = body_hit = head_hit = any_hit = 0
    for i, e in enumerate(meta):
        gt = e["labels"]
        recs = records[i]
        kind = e["kind"]
        st = per_kind.setdefault(kind, {"n": 0, "pts": 0.0, "eye": 0,
                                        "head": 0, "body": 0, "miss": 0,
                                        "neg_fp": 0})
        st["n"] += 1
        if kind == "negative":
            n_neg += 1
            fp = any(int(r[4]) >= C.CAM_THR[int(r[5])] for r in recs)
            neg_fp += int(fp)
            st["neg_fp"] += int(fp)
            continue
        n_pos += 1
        body = gt.get("body")
        head = gt.get("head")
        eyes = gt.get("eyes") or []
        b_ok = h_ok = e_ok = False
        for r in recs:
            cx, cy, bw, bh, score, slot = r
            if score < C.CAM_THR[int(slot)]:
                continue
            c = [cx, cy]
            if slot in (4, 5) and body and inside(c, body, 0.15):
                b_ok = True
            if slot in (0, 1) and head and (inside(c, head, 0.45) or
                                            (body and inside(c, body, 0.0))):
                h_ok = True
            if slot in (2, 3) and eyes:
                if any(((cx - p[0]) ** 2 + (cy - p[1]) ** 2) ** 0.5 <= 12.0
                       for p in eyes):
                    e_ok = True
        v = "eye" if e_ok else "head" if h_ok else "body" if b_ok else "miss"
        p = {"eye": 1.0, "head": 0.8, "body": 0.55, "miss": 0.0}[v]
        st["pts"] += p
        st[v] += 1
        body_hit += int(b_ok)
        head_hit += int(h_ok)
        eye_hit += int(e_ok)
        any_hit += int(b_ok or h_ok or e_ok)
        pts += p
    pos_avg = 100.0 * pts / max(1, n_pos)
    neg_rate = 100.0 * neg_fp / max(1, n_neg)
    for k, st in per_kind.items():
        st["pos_avg"] = round(100.0 * st["pts"] / max(1, st["n"]), 3)
        if k == "negative":
            st["neg_fp_rate"] = round(100.0 * st["neg_fp"] / max(1, st["n"]), 3)
        else:
            for v in ("eye", "head", "body", "miss"):
                st[v + "_pct"] = round(100.0 * st[v] / max(1, st["n"]), 3)
    return {
        "n_pos": n_pos, "n_neg": n_neg,
        "body_recall_pct": round(100.0 * body_hit / max(1, n_pos), 3),
        "head_recall_pct": round(100.0 * head_hit / max(1, n_pos), 3),
        "eye_recall_pct": round(100.0 * eye_hit / max(1, n_pos), 3),
        "any_recall_pct": round(100.0 * any_hit / max(1, n_pos), 3),
        "pos_avg": round(pos_avg, 4),
        "neg_fp_frames": neg_fp,
        "neg_fp_rate": round(neg_rate, 3),
        "val_score": round(pos_avg - 0.40 * neg_rate, 4),
        "per_kind": per_kind,
    }


def exact_validate(model, body_path, split="val"):
    meta = json.loads((C.CACHE / split / "meta.json").read_text(encoding="utf-8"))
    imgs = np.load(C.CACHE / split / "images_u8.npy", mmap_mode="r")
    body = model.repack(body_path)
    runner = X.ExactRunner(body, batch=8)
    canvases = [np.asarray(imgs[i], np.uint8) for i in range(len(meta))]
    f, c, recs = runner.heads(canvases, batch=8)
    return val_metrics(meta, recs), body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--anchor-weight", type=float, default=0.40)
    ap.add_argument("--v2-weight", type=float, default=0.15)
    ap.add_argument("--obj-weight", type=float, default=4.0)
    ap.add_argument("--cls-weight", type=float, default=4.0)
    ap.add_argument("--box-weight", type=float, default=2.0)
    ap.add_argument("--anchor-neg-mult", type=float, default=1.8)
    ap.add_argument("--anchor-hard-mult", type=float, default=1.5)
    ap.add_argument("--anchor-easy-mult", type=float, default=1.2)
    ap.add_argument("--neg-weight", type=float, default=1.2)
    ap.add_argument("--neg-obj-weight", type=float, default=0.40)
    ap.add_argument("--neg-obj-margin", type=float, default=0.15)
    ap.add_argument("--kind-weights", default=(
        "distant_flight=3.0,flock=3.0,distant_perch=2.0,distant_branch=2.0,"
        "distant_shrink=2.0,clean=1.0,lowlight=1.3,blur=1.3,backlit=1.2,negative=1.0"))
    ap.add_argument("--anchor-mask", default="not_gt",
                    choices=["v2", "not_gt"])
    ap.add_argument("--save-every", type=int, default=48)
    ap.add_argument("--tag", default="r20A")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--init", default="s2b")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(20261220)
    np.random.seed(20261220)
    kind_w = {}
    for chunk in args.kind_weights.split(","):
        if "=" in chunk:
            k, v = chunk.split("=", 1)
            kind_w[k.strip()] = float(v)
    hard_kinds = {"clean", "lowlight", "blur"}
    easy_kinds = {"backlit", "distant_shrink"}

    train = R20TrainSet(args.train_split)
    n = len(train) if not args.limit else min(args.limit, len(train))
    log(f"[data] {n}/{len(train.meta)} training samples")
    # kind histogram
    hist = {}
    for e in train.meta[:n]:
        hist[e["kind"]] = hist.get(e["kind"], 0) + 1
    log(f"[data] kinds={hist}")

    val_meta = json.loads((C.CACHE / args.val_split / "meta.json").read_text(encoding="utf-8"))
    val_imgs = np.load(C.CACHE / args.val_split / "images_u8.npy", mmap_mode="r")
    val_canvases = [np.asarray(val_imgs[i], np.uint8) for i in range(len(val_meta))]
    log(f"[val] {len(val_meta)} samples")

    if args.init == "s2b":
        body0 = X.load_body("s2b")
    else:
        body0 = X.load_body(args.init)
    model = M.PhysicalMirror(body0, device=args.device)
    log(f"[init] {args.init}:{C.sha256_bytes(body0)[:16]} weights")
    n_params = int(model.weight.numel() + model.bias.numel())

    v2_runner = X.ExactRunner(body0, batch=8)
    f0, c0, r0 = v2_runner.heads(val_canvases, batch=8)
    base = val_metrics(val_meta, r0)
    log(f"[baseline S2b val] {json.dumps({k: v for k, v in base.items() if k != 'per_kind'})}")
    C.write_json(C.EVAL / f"{args.tag}_val_baseline.json", base)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99),
                            eps=1e-8, weight_decay=0.0)
    steps_per_epoch = math.ceil(n / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = min(40, max(1, total_steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) *
        (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps))))))

    order = np.arange(n)
    history = []
    global_step = 0
    saved = []
    for ep in range(args.epochs):
        model.train()
        np.random.shuffle(order)
        t0 = time.perf_counter()
        run = {}
        for s in range(0, n, args.batch):
            idx = order[s:s + args.batch]
            items = [train[int(i)] for i in idx]
            b = collate(items)
            img = b["image"].to(args.device)
            targets = {"fine": {k: v.to(args.device) for k, v in b["fine"].items()},
                       "coarse": {k: v.to(args.device) for k, v in b["coarse"].items()}}
            s2f = b["s2b_fine"].to(args.device)
            s2c = b["s2b_coarse"].to(args.device)
            kinds = [str(train.meta[int(i)]["kind"]) for i in idx]
            sw = torch.tensor([kind_w.get(k, 1.0) for k in kinds],
                              dtype=torch.float32, device=args.device)
            am = torch.tensor(
                [args.anchor_neg_mult if k == "negative"
                 else args.anchor_hard_mult if k in hard_kinds
                 else args.anchor_easy_mult if k in easy_kinds else 1.0
                 for k in kinds], dtype=torch.float32, device=args.device)
            isneg = torch.tensor([1.0 if k == "negative" else 0.0 for k in kinds],
                                 dtype=torch.float32, device=args.device)
            fine, coarse = model(img, qat=True)
            losses = T.dual_teacher_loss(
                fine, coarse, targets, s2f, s2c,
                anchor_weight=args.anchor_weight, obj_weight=args.obj_weight,
                cls_weight=args.cls_weight, box_weight=args.box_weight,
                v2_weight=args.v2_weight, sample_w=sw, anchor_mult=am,
                is_neg=isneg, neg_obj_weight=args.neg_obj_weight,
                neg_obj_margin=args.neg_obj_margin,
                anchor_mask_mode=args.anchor_mask)
            opt.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            for k, v in losses.items():
                run[k] = run.get(k, 0.0) + float(v.detach())
            done = s + len(idx)
            if (s // args.batch) % 16 == 0:
                el = time.perf_counter() - t0
                vram = (torch.cuda.max_memory_allocated() / 2**30
                        if torch.cuda.is_available() else 0.0)
                log(f"[e{ep} {done}/{n}] " +
                    " ".join(f"{k}={run[k]/max(1,(s//args.batch)+1):.4f}"
                             for k in ("total", "obj", "cls", "box", "v2", "neg")) +
                    f" {1000*el/max(1,done):.0f}ms/sample vram={vram:.2f}G")
            if global_step % args.save_every == 0 or done == n:
                ck = C.CKPT / f"{args.tag}_s{global_step:04d}.pt"
                torch.save({"weight": model.weight.detach().cpu(),
                            "bias": model.bias.detach().cpu(),
                            "step": global_step, "epoch": ep}, ck)
                bp = C.CKPT / f"{args.tag}_s{global_step:04d}.bin"
                bp.write_bytes(model.repack())
                vm, body = exact_validate(model, bp, args.val_split)
                vm.update({"step": global_step, "epoch": ep,
                           "body_sha256": C.sha256_bytes(body),
                           "body_bytes": len(body),
                           "lr": opt.param_groups[0]["lr"]})
                C.write_json(C.EVAL / f"{args.tag}_val_s{global_step:04d}.json", vm)
                saved.append({"step": global_step, "epoch": ep,
                              "ckpt": str(ck), "body": str(bp),
                              "body_sha256": vm["body_sha256"],
                              "val_score": vm["val_score"],
                              "pos_avg": vm["pos_avg"],
                              "neg_fp": vm["neg_fp_frames"],
                              "per_kind": vm["per_kind"]})
                log(f"[val s{global_step}] {json.dumps({k: v for k, v in vm.items() if k not in ('per_kind','body_sha256')})}")
        epoch = {k: round(v / steps_per_epoch, 5) for k, v in run.items()}
        epoch.update({"epoch": ep, "seconds": round(time.perf_counter() - t0, 1)})
        history.append(epoch)
        log(f"[e{ep}] {json.dumps(epoch)}")

    torch.save({"weight": model.weight.detach().cpu(),
                "bias": model.bias.detach().cpu(), "epoch": args.epochs - 1},
               C.CKPT / f"{args.tag}_final.pt")
    (C.CKPT / f"{args.tag}_final.bin").write_bytes(model.repack())
    C.write_json(C.EVAL / f"{args.tag}_history.json",
                 {"history": history, "baseline": base, "saved": saved,
                  "args": vars(args), "n_params": n_params,
                  "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3)})
    log(f"[done] steps={global_step} saved={len(saved)} "
        f"vram_max={torch.cuda.max_memory_allocated()/2**30:.2f}G")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
