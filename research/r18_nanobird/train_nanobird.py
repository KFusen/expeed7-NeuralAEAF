#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train Z8-NanoBird: QFL quality head + 1-D SimCC eye head, FP32 then QAT.

The model is 0.712 MMAC at 64x48x3 and exports to a <25 KB Z8AI v1 blob.
Everything (checkpoints, history, logs) stays inside stage_r18_nanobird/.

Loss
----
* ``out[0]``  : binary Quality Focal Loss.  During a short warm-up q = label;
  afterwards q = exp(-||pred_eye - gt_eye||_px / sigma) on eye-visible bird
  crops, q = 0.5 on birds without a visible eye and q = 0 on hard negatives.
  The eye error is measured in the 96x64 crop frame (sigma = 8 px), so the
  confidence is calibrated to the model's own localisation quality and the
  same logit doubles as the false-positive veto.
* ``out[1]``  : BCE eye-visibility.
* ``out[2:82]``: 48 x-bins + 32 y-bins Gaussian soft-target SimCC CE, masked to
  eye-visible positives, plus a 0.1-weighted softmax-expectation Smooth-L1.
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

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from selftrain.train.bird_metrics import auroc  # noqa: E402
from selftrain.train.simcc import (  # noqa: E402
    BINS_X,
    BINS_Y,
    decode_float,
    gaussian_targets,
    simcc_ce,
    simcc_expectation,
)
from nb_data import (  # noqa: E402
    load_cub1200,
    load_neg_test,
    make_train_dataset,
    make_val_dataset,
    tensors_from_u8,
    train_loader,
    val_loader,
)
from nb_model import build_model, model_stats, spec_for  # noqa: E402

CKPT = HERE / "checkpoints"
LOGS = HERE / "logs"
for _d in (CKPT, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

QFL_BETA = 2.0
QFL_SIGMA_PX = 8.0     # in the 96x64 crop frame
WARMUP_EPOCHS = 4


def qfl_binary(logits: torch.Tensor, q: torch.Tensor, beta: float = QFL_BETA) -> torch.Tensor:
    """Quality Focal Loss (binary): |q - p|^beta * BCE(p, q)."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, q, reduction="none")
    return ((p - q).abs().pow(beta) * ce).mean()


def quality_targets(
    logits: torch.Tensor,
    target: torch.Tensor,
    warmup: bool,
) -> torch.Tensor:
    label = target[:, 0]
    visible = target[:, 1]
    if warmup:
        return label.clamp(0.0, 1.0)
    coords = target[:, 2:4]
    pred = simcc_expectation(logits[:, 2 : 2 + BINS_X], logits[:, 2 + BINS_X :]).detach()
    err_px = torch.linalg.vector_norm(
        (pred - coords) * coords.new_tensor([96.0, 64.0]), dim=1
    )
    q = torch.exp(-err_px / QFL_SIGMA_PX)
    q = torch.where(visible > 0.5, q, torch.full_like(q, 0.5))
    q = torch.where(label > 0.5, q, torch.zeros_like(q))
    return q.clamp(0.0, 1.0)


def compute_losses(
    out: torch.Tensor, target: torch.Tensor, warmup: bool
) -> tuple[torch.Tensor, dict]:
    label = target[:, 0]
    visible = target[:, 1]
    coords = target[:, 2:4]
    z_bird = out[:, 0]
    z_vis = out[:, 1]
    x_logits = out[:, 2 : 2 + BINS_X]
    y_logits = out[:, 2 + BINS_X : 2 + BINS_X + BINS_Y]
    q = quality_targets(out, target, warmup)
    loss_qfl = qfl_binary(z_bird, q)
    loss_vis = F.binary_cross_entropy_with_logits(z_vis, visible)
    eye_mask = ((label > 0.5) & (visible > 0.5)).float()
    loss_simcc = simcc_ce(x_logits, y_logits, coords, eye_mask)
    expectation = simcc_expectation(x_logits, y_logits)
    aux = F.smooth_l1_loss(
        expectation, coords, reduction="none", beta=0.02
    ).mean(dim=1)
    loss_aux = (aux * eye_mask).sum() / eye_mask.sum().clamp_min(1.0)
    total = loss_qfl + 0.5 * loss_vis + loss_simcc + 0.1 * loss_aux
    return total, {
        "qfl": float(loss_qfl.detach()),
        "vis": float(loss_vis.detach()),
        "simcc": float(loss_simcc.detach()),
        "aux": float(loss_aux.detach()),
        "q_mean": float(q.mean().detach()),
    }


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device, *, tag: str) -> dict:
    model.eval()
    outs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        out = model(images)
        outs.append(out.float().cpu().numpy())
        targets.append(batch["target"].numpy())
    out = np.concatenate(outs, 0)
    target = np.concatenate(targets, 0)
    label = target[:, 0]
    visible = target[:, 1]
    coords = target[:, 2:4]
    p_bird = 1.0 / (1.0 + np.exp(-out[:, 0]))
    p_vis = 1.0 / (1.0 + np.exp(-out[:, 1]))
    pred = decode_float(out[:, 2 : 2 + BINS_X], out[:, 2 + BINS_X : 2 + BINS_X + BINS_Y])
    mask = (label > 0.5) & (visible > 0.5)
    err = np.linalg.norm((pred[mask] - coords[mask]) * np.asarray([96.0, 64.0]), axis=1)
    auc = float(auroc(label > 0.5, p_bird))
    q_actual = np.exp(-err / QFL_SIGMA_PX)
    q_pred = p_bird[mask]
    corr = float(np.corrcoef(q_pred, q_actual)[0, 1]) if err.size > 2 else float("nan")
    result = {
        "tag": tag,
        "n": int(label.size),
        "positives": int((label > 0.5).sum()),
        "negatives": int((label <= 0.5).sum()),
        "auroc": auc,
        "p_bird_pos_mean": float(p_bird[label > 0.5].mean()),
        "p_bird_neg_mean": float(p_bird[label <= 0.5].mean()),
        "vis_acc": float(((p_vis > 0.5) == (visible > 0.5)).mean()),
        "eye_n": int(err.size),
        "eye_median_px": float(np.median(err)) if err.size else float("nan"),
        "eye_mean_px": float(err.mean()) if err.size else float("nan"),
        "eye_hit12_pct": float(100.0 * (err <= 12.0).mean()) if err.size else 0.0,
        "eye_hit24_pct": float(100.0 * (err <= 24.0).mean()) if err.size else 0.0,
        "eye_hit5_pct": float(100.0 * (err <= 5.0).mean()) if err.size else 0.0,
        "qfl_quality_corr": corr,
        "qfl_quality_mae": float(np.abs(q_pred - q_actual).mean()) if err.size else float("nan"),
    }
    # a single scalar used for model selection on val only
    result["select_score"] = round(result["eye_hit12_pct"] + 20.0 * auc, 4)
    return result


def save_checkpoint(path: pathlib.Path, model, spec, epoch: int, qat: bool, metrics: dict, history) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": int(epoch),
            "qat": bool(qat),
            "bn_folded": False,
            "metrics": metrics,
            "history": history,
            "spec": {
                "name": spec.name,
                "in_w": spec.in_w,
                "in_h": spec.in_h,
                "in_c": spec.in_c,
                "out_dim": spec.out_dim,
            },
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32-epochs", type=int, default=22)
    ap.add_argument("--qat-epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--qat-lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=20270118)
    ap.add_argument("--arch", choices=("base", "fine"), default="base")
    args = ap.parse_args(argv)

    spec = spec_for(args.arch)
    prefix = "nanobird" if args.arch == "base" else f"nanobird_{args.arch}"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device} arch={args.arch} stats={json.dumps(model_stats(args.arch))}", flush=True)

    train_ds = make_train_dataset()
    val_ds = make_val_dataset()
    if args.smoke:
        train_ds.dataset.positive_rows = train_ds.dataset.positive_rows[:256]
        train_ds.dataset.negative_rows = train_ds.dataset.negative_rows[:256]
        train_ds.dataset._negative_per_epoch = 256
        train_ds.dataset.rows = (
            train_ds.dataset.positive_rows + train_ds.dataset.negative_rows
        )
        val_ds.dataset.positive_rows = val_ds.dataset.positive_rows[:64]
        val_ds.dataset.negative_rows = val_ds.dataset.negative_rows[:64]
        val_ds.dataset.rows = val_ds.dataset.positive_rows + val_ds.dataset.negative_rows
        args.fp32_epochs = min(args.fp32_epochs, 1)
        args.qat_epochs = min(args.qat_epochs, 1)
    print(
        f"[data] train={len(train_ds)} (pos={len(train_ds.dataset.positive_rows)} "
        f"neg={len(train_ds.dataset.negative_rows)}) val={len(val_ds)}",
        flush=True,
    )

    tl = train_loader(train_ds, args.batch, args.workers)
    vl = val_loader(val_ds, 256, min(4, args.workers))

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    total_epochs = args.fp32_epochs + args.qat_epochs
    history: list[dict] = []
    best = {"score": -1.0, "epoch": -1, "metrics": None}
    best_qat = {"score": -1.0, "epoch": -1, "metrics": None}
    qat_started = False
    t_start = time.perf_counter()

    for epoch in range(total_epochs):
        in_qat = epoch >= args.fp32_epochs
        if in_qat and not qat_started:
            model.set_qat(True)
            qat_started = True
            print(f"[qat] enabled at epoch {epoch}", flush=True)
        if hasattr(train_ds.dataset, "set_epoch"):
            train_ds.dataset.set_epoch(epoch)

        qat_idx = epoch - args.fp32_epochs
        if in_qat:
            t = qat_idx / max(1, args.qat_epochs)
            lr = args.qat_lr * 0.5 * (1.0 + math.cos(math.pi * t))
        else:
            t = epoch / max(1, args.fp32_epochs)
            warm = min(1.0, (epoch + 1) / 2.0)
            lr = args.lr * warm * 0.5 * (1.0 + math.cos(math.pi * t))
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        running = {"loss": 0.0, "qfl": 0.0, "vis": 0.0, "simcc": 0.0, "aux": 0.0}
        steps = 0
        t0 = time.perf_counter()
        warmup = epoch < WARMUP_EPOCHS
        for batch in tl:
            images = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            out = model(images)
            loss, parts = compute_losses(out, target, warmup)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running["loss"] += float(loss.detach())
            for key in ("qfl", "vis", "simcc", "aux"):
                running[key] += parts[key]
            steps += 1
        stats = {k: v / max(1, steps) for k, v in running.items()}
        row = {
            "epoch": epoch,
            "qat": in_qat,
            "lr": lr,
            "warmup_q": warmup,
            "train_loss": round(stats["loss"], 6),
            "train_qfl": round(stats["qfl"], 6),
            "train_vis": round(stats["vis"], 6),
            "train_simcc": round(stats["simcc"], 6),
            "train_aux": round(stats["aux"], 6),
            "sec": round(time.perf_counter() - t0, 2),
        }
        print(f"[epoch {epoch:02d}] {json.dumps(row)}", flush=True)
        if (epoch + 1) % args.val_every == 0 or epoch == total_epochs - 1:
            val = evaluate(model, vl, device, tag=f"val_e{epoch}")
            row["val"] = val
            print(f"[val {epoch:02d}] {json.dumps(val)}", flush=True)
            if val["select_score"] > best["score"]:
                best = {
                    "score": val["select_score"],
                    "epoch": epoch,
                    "metrics": val,
                    "qat": in_qat,
                }
                save_checkpoint(
                    CKPT / f"{prefix}_best.pt", model, spec, epoch, in_qat, val, history
                )
            if in_qat and val["select_score"] > best_qat["score"]:
                best_qat = {
                    "score": val["select_score"],
                    "epoch": epoch,
                    "metrics": val,
                }
                save_checkpoint(
                    CKPT / f"{prefix}_best_qat.pt", model, spec, epoch, in_qat, val, history
                )
        history.append(row)
        save_checkpoint(
            CKPT / f"{prefix}_last.pt", model, spec, epoch, in_qat, row.get("val", {}), history
        )
        (LOGS / f"train_history_{args.arch}.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )

    summary = {
        "best": best,
        "best_qat": best_qat,
        "epochs": total_epochs,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "stats": model_stats(args.arch),
        "history": history,
    }
    (LOGS / f"train_summary_{args.arch}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[done] best={json.dumps(best)} wall={summary['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
