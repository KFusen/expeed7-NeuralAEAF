#!/usr/bin/env python3
"""Z8-NPDNet-v4 (cross-window self-attention + joint 1D CNN refinement) end-to-end train / QAT INT8 / export / benchmark / parity vectors.

Combined real Z 8 + NIKKOR Z 24-70mm f/2.8 S dataset (48 files, 6,144 windows):
  train/aug pool (35 files, 4,480 windows):
      gen1   00..17
      batch2 00..15,17
  held-out blind test (12 files, 1,536 windows):
      gen1   18..23 (positive regime)
      batch2 18..23 (negative/zero/positive regime)
  unseen all-red-box diagnostic (excluded from training):
      batch2 16 (8 frames, 128 windows, all D==3)

Outputs in the current workspace:
  z8_npd_weights_int8.h, z8_npd_weights_int8.npz, model_manifest.json,
  eval_report.json, parity_vectors.bin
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
sys.path.insert(0, str(HERE))

import dataset_z8npd as D
import v135_encoder_pools as V135
from model_z8npd import (
    Z8NPDNet16, infer_frame_int8, write_weights_header,
    readout_disp_px, gaussian_target, SIGMA_TARGET,
)

WEIGHTS_HEADER = HERE / "z8_npd_weights_int8.h"
WEIGHTS_NPZ = HERE / "z8_npd_weights_int8.npz"
MANIFEST_JSON = HERE / "model_manifest.json"
EVAL_JSON = HERE / "eval_report.json"
PARITY_BIN = HERE / "parity_vectors.bin"
QAT_STATE = HERE / "z8_npd_qat_state.pt"
FP32_STATE = HERE / "z8_npd_fp32_state.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NOISE_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30]
SYMMETRY_TARGETS = np.linspace(-32.0, 32.0, 17)  # -32,-28,...,+32


# ---------------------------------------------------------------------------
# Training data pipelines
# ---------------------------------------------------------------------------
def make_window_batch(rng, aug, n: int = 128):
    fs = np.empty((n, 4, 65), dtype=np.uint8)
    disp = np.empty(n, dtype=np.float32)
    qt = np.empty(n, dtype=np.float32)
    for i in range(n):
        if rng.random() < 0.35:
            s = aug.sample_window(rng, noise_override=float(rng.uniform(0.0, 0.0015)))
        else:
            s = aug.sample_window(rng)
        fs[i] = s["features"]
        disp[i] = s["disp"]
        qt[i] = s["quality_target"]
    return (torch.from_numpy(D.features_to_float(fs)).to(DEVICE),
            torch.from_numpy(disp).to(DEVICE),
            torch.from_numpy(qt).to(DEVICE))


def build_reject_pool(ds: D.Z8NPDDataset):
    """All Nikon-rejected train curves with quality/validity calibration targets.

    Dominant-valley curves (depth >= 0.30, support >= 10 samples) are treated as
    usable single-window curves (quality 0.80); empty/flat curves target 0.05 so
    the confidence heads learn to reject all-zero or flat red-box inputs.
    """
    feats = []
    qt = []
    for w in ds.train_windows():
        if w.is_clean:
            continue
        dL = D.curve_valley_depth(w.L)
        dR = D.curve_valley_depth(np.asarray(w.R)[::-1])
        depth = min(dL, dR)
        support = min(int(np.count_nonzero(w.L)), int(np.count_nonzero(w.R)))
        if support >= 10 and depth >= 0.30:
            q = 0.80
        else:
            q = 0.05
        feats.append(D.normalize_window_features(w.L, w.R))
        qt.append(q)
    return np.stack(feats).astype(np.uint8), np.array(qt, dtype=np.float32)


def make_reject_window_batch(rng, pool, n: int = 128):
    feats, qt = pool
    idx = rng.integers(0, len(feats), size=n)
    return (torch.from_numpy(D.features_to_float(feats[idx])).to(DEVICE),
            torch.from_numpy(qt[idx]).to(DEVICE))


def make_reject_frame_batch(rng, pool, nf: int = 8):
    feats, qt = pool
    idx = rng.integers(0, len(feats), size=nf * 16)
    x = feats[idx].reshape(nf, 16, 4, 65)
    q = qt[idx].reshape(nf, 16)
    v = np.where(q > 0.5, 0.85, 0.05).astype(np.float32)
    return (torch.from_numpy(D.features_to_float(x)).to(DEVICE),
            torch.from_numpy(q).to(DEVICE),
            torch.from_numpy(v).to(DEVICE))


def make_frame_batch(rng, aug, nf: int = 8):
    fs = np.empty((nf, 16, 4, 65), dtype=np.uint8)
    dsg = np.empty((nf, 16), dtype=np.float32)
    dfu = np.empty((nf, 16), dtype=np.float32)
    qt = np.empty((nf, 16), dtype=np.float32)
    vt = np.empty((nf, 16), dtype=np.float32)
    occ = np.empty((nf, 16), dtype=np.float32)
    for i in range(nf):
        s = aug.sample_branch_frame(rng)
        fs[i] = s["features"]
        dsg[i] = s["disp_single"]
        dfu[i] = s["disp_fused"]
        qt[i] = s["quality_target"]
        vt[i] = s["valid_target"]
        occ[i] = s["occluded"].astype(np.float32)
    return (torch.from_numpy(D.features_to_float(fs)).to(DEVICE),
            torch.from_numpy(dsg).to(DEVICE),
            torch.from_numpy(dfu).to(DEVICE),
            torch.from_numpy(qt).to(DEVICE),
            torch.from_numpy(vt).to(DEVICE),
            torch.from_numpy(occ).to(DEVICE))


def build_real_clean_pool(ds: D.Z8NPDDataset):
    """Unmodified clean train windows plus their exact sign-flipped mirrors.

    Source is ds.train_windows() only (no held-out / diagnostic leakage).
    Mirroring L[::-1], R[::-1] reverses both L and R_rev, so disp -> -disp.
    """
    feats, mirr, disp = [], [], []
    for w in ds.train_windows():
        if not w.is_clean:
            continue
        L = np.asarray(w.L)
        R = np.asarray(w.R)
        feats.append(D.normalize_window_features(L, R))
        mirr.append(D.normalize_window_features(L[::-1].copy(), R[::-1].copy()))
        disp.append(float(w.gt_disp_px))
    return (np.stack(feats).astype(np.uint8), np.stack(mirr).astype(np.uint8),
            np.array(disp, dtype=np.float32))


def make_real_clean_batch(rng, real_pool, n: int = 128):
    """Half unmodified real windows, half mirrored (-disp)."""
    feats, _mirr, disp = real_pool
    idx = rng.integers(0, len(disp), size=n)
    fs = feats[idx]
    d = disp[idx]
    qt = np.full(n, 0.90, dtype=np.float32)  # same target as augmented clean
    return (torch.from_numpy(D.features_to_float(fs)).to(DEVICE),
            torch.from_numpy(d).to(DEVICE),
            torch.from_numpy(qt).to(DEVICE))


def focus_readout_loss(pred, tgt):
    """Per-sample readout loss, up-weighted 3x near focus lock."""
    w_focus = 1.0 + 2.0 * (tgt.abs() < 2.5).float()
    return F.smooth_l1_loss(pred, tgt, beta=0.15, reduction="none") * w_focus


def shrinkage_penalty(pred, tgt):
    """Squared mean signed radial bias over |tgt| > 0.5 px (zero-shrinkage)."""
    m = (tgt.abs() > 0.5).float()
    radial = ((pred - tgt) * torch.sign(tgt) * m).sum() / (m.sum() + 1e-8)
    return radial ** 2


def compute_losses(model, step_kind, batch):
    if step_kind in ("window", "real_window"):
        x, disp, qt = batch
        sc, q, _feat = model.forward_stage_a(x)
        tgt = gaussian_target(disp, DEVICE)
        loss_map = F.mse_loss(sc, tgt)
        ro = readout_disp_px(sc)
        loss_ro = focus_readout_loss(ro, disp).mean()
        loss_shrink = shrinkage_penalty(ro, disp)
        loss_q = F.mse_loss(q, qt)
        loss = (4.0 * loss_map + 1.8 * loss_ro + 0.8 * loss_shrink
                + 0.5 * loss_q)
        return loss, dict(map=float(loss_map), readout=float(loss_ro),
                          shrink=float(loss_shrink), quality=float(loss_q))
    xf, dsg, dfu, qt, vt, occ = batch
    out = model.forward_frames(xf)
    sc = out["score_single"].reshape(-1, 65)
    q = out["quality"].reshape(-1)
    vs = out["valid"].reshape(-1)
    sg = dsg.reshape(-1)
    fu = dfu.reshape(-1)
    qtf = qt.reshape(-1)
    vtf = vt.reshape(-1)
    clean_mask = (occ.reshape(-1) < 0.5).float()
    cm = clean_mask[:, None]
    tgt = gaussian_target(sg, DEVICE)
    loss_map = (((sc - tgt) ** 2) * cm).sum() / (cm.sum() * 65 + 1e-8)
    ro = readout_disp_px(sc)
    loss_ro = ((focus_readout_loss(ro, sg) * clean_mask).sum()
               / (clean_mask.sum() + 1e-8))
    loss_q = F.mse_loss(q, qtf)
    tgt_f = gaussian_target(fu, DEVICE)
    fout = out["score_fused"].reshape(-1, 65)
    loss_fm = F.mse_loss(fout, tgt_f)
    ro_f = readout_disp_px(fout)
    loss_fr = focus_readout_loss(ro_f, fu).mean()
    loss_fshrink = shrinkage_penalty(ro_f, fu)
    loss_v = F.mse_loss(vs, vtf)
    loss = (4.0 * loss_map + 1.5 * loss_ro + 0.5 * loss_q
            + 4.0 * loss_fm + 2.5 * loss_fr + 0.8 * loss_fshrink
            + 0.5 * loss_v)
    return loss, dict(map=float(loss_map), readout=float(loss_ro),
                      quality=float(loss_q), fused_map=float(loss_fm),
                      fused_readout=float(loss_fr),
                      fused_shrink=float(loss_fshrink), valid=float(loss_v))


def sparsify_positive_frames(rng, feats, mask, p: float = 0.25):
    """With probability p per frame keep only k in [2,5] active windows (those
    with mask > 0.5) and zero all other windows' features, so 2..5 agreeing
    high-Q windows in an otherwise-empty frame (red-box / single-point AF) are
    learned as VALID.  Returns (feats, mask, keep) with keep[b,w]=1 on kept
    windows of sparsified frames; zeroed windows get mask=0 (no map loss)."""
    feats = feats.copy()
    mask = mask.copy()
    keep = np.zeros(mask.shape, dtype=np.float32)
    for b in range(feats.shape[0]):
        if rng.random() >= p:
            continue
        active = np.flatnonzero(mask[b] > 0.5)
        if len(active) < 2:
            continue
        k = min(int(rng.integers(2, 6)), len(active))
        kept = rng.choice(active, size=k, replace=False)
        drop = np.ones(16, dtype=bool)
        drop[kept] = False
        feats[b, drop] = 0
        mask[b, drop] = 0.0
        keep[b, kept] = 1.0
    return feats, mask, keep


def make_v135_clean_batch(rng, pool, n: int = 128, probs=None):
    feats, mirr, disp = pool
    if probs is not None:
        idx = rng.choice(len(disp), size=n, p=probs)
    else:
        idx = rng.integers(0, len(disp), size=n)
    flip = rng.random(n) < 0.5
    fs = np.where(flip[:, None, None], mirr[idx], feats[idx])
    d = np.where(flip, -disp[idx], disp[idx]).astype(np.float32)
    qt = np.full(n, 0.90, dtype=np.float32)
    return (torch.from_numpy(D.features_to_float(fs)).to(DEVICE),
            torch.from_numpy(d).to(DEVICE),
            torch.from_numpy(qt).to(DEVICE))


def make_v135_enc_batch(rng, pool, nf: int = 8):
    probs = pool["probs"]
    idx = rng.choice(len(probs), size=nf, p=probs)
    feats, mask, keep = sparsify_positive_frames(
        rng, pool["feats"][idx], pool["mask"][idx], 0.25)
    q = pool["q"][idx].copy()
    v = pool["v"][idx].copy()
    sp = keep.sum(axis=1) > 0                       # sparsified frames
    zeroed = sp[:, None] & (keep < 0.5) & (pool["mask"][idx] > 0.5)
    v[keep > 0.5] = 1.0                             # kept windows: valid target 1.0
    q[zeroed] = 0.0                                 # gated windows output exactly 0
    v[zeroed] = 0.0
    return (torch.from_numpy(D.features_to_float(feats)).to(DEVICE),
            torch.from_numpy(pool["disp"][idx]).to(DEVICE),
            torch.from_numpy(mask).to(DEVICE),
            torch.from_numpy(q).to(DEVICE),
            torch.from_numpy(v).to(DEVICE))


def make_v135_bokeh_batch(rng, pool, nf: int = 8):
    idx = rng.choice(len(pool["feats"]), size=nf, p=pool["probs"])
    return (torch.from_numpy(D.features_to_float(pool["feats"][idx])).to(DEVICE),)


def readout_loss_v3(pred, tgt):
    """focus_readout_loss, but smooth_l1(beta=0.5) for heavy defocus |gt|>15."""
    heavy = (tgt.abs() > 15.0).float()
    return (heavy * F.smooth_l1_loss(pred, tgt, beta=0.5, reduction="none")
            + (1.0 - heavy) * focus_readout_loss(pred, tgt))


def compute_enc_frame_loss(model, batch):
    xf, disp, mask, qt, vt = batch
    out = model.forward_frames(xf)
    m = mask.reshape(-1) > 0.5
    d = disp.reshape(-1)
    loss_q = F.mse_loss(out["quality"].reshape(-1), qt.reshape(-1))
    loss_v = F.mse_loss(out["valid"].reshape(-1), vt.reshape(-1))
    zero = torch.zeros((), device=xf.device)
    parts = dict(quality=float(loss_q), valid=float(loss_v))
    loss = 0.5 * loss_q + 0.5 * loss_v
    if bool(m.any()):
        dm = d[m]
        tgt = gaussian_target(dm, DEVICE)
        for name, w_map, w_ro, key in (("a", 4.0, 1.5, "score_single"),
                                       ("b", 4.0, 2.5, "score_fused")):
            sc = out[key].reshape(-1, 65)[m]
            lmap = F.mse_loss(sc, tgt)
            ro = readout_disp_px(sc)
            lro = readout_loss_v3(ro, dm).mean()
            lsh = shrinkage_penalty(ro, dm)
            loss = loss + w_map * lmap + w_ro * lro + 0.8 * lsh
            parts[f"{name}_map"] = float(lmap)
            parts[f"{name}_ro"] = float(lro)
    return loss, parts


def compute_bokeh_neg_loss(model, batch):
    (xf,) = batch
    out = model.forward_frames(xf)
    flat = torch.full_like(out["score_single"], 0.25)
    q003 = torch.full_like(out["quality"], 0.03)
    v003 = torch.full_like(out["valid"], 0.03)
    loss = (0.8 * F.mse_loss(out["score_single"], flat)
            + 0.8 * F.mse_loss(out["score_fused"], flat)
            + 1.0 * F.mse_loss(out["quality"], q003)
            + 1.0 * F.mse_loss(out["valid"], v003))
    return loss, dict(bokeh_q=float(out["quality"].mean()),
                      bokeh_v=float(out["valid"].mean()))


def build_real_clean_frame_pool(ds: D.Z8NPDDataset, v135=None, min_valid: int = 6):
    """Real clean 16-window frames (n_valid >= min_valid): NIKKOR train frames
    plus v135 train frames, original and whole-frame mirrored (disp -> -disp)."""
    feats, disp, mask = [], [], []
    for fr in ds.train_frames():
        ok = np.array([bool(w.is_clean) for w in fr.windows], dtype=np.float32)
        if int(ok.sum()) < min_valid:
            continue
        d0 = np.array([float(w.gt_disp_px) if w.is_clean else 0.0
                       for w in fr.windows], dtype=np.float32)
        f0 = np.stack([D.normalize_window_features(w.L, w.R)
                       for w in fr.windows]).astype(np.uint8)
        fm = np.stack([D.normalize_window_features(
            np.asarray(w.L)[::-1].copy(), np.asarray(w.R)[::-1].copy())
            for w in fr.windows]).astype(np.uint8)
        feats += [f0, fm]
        disp += [d0, -d0]
        mask += [ok, ok]
    n_nik = len(feats)
    NIKKOR_SHARE = 0.27
    if v135 is not None and len(v135["clean_frames"]["feats"]):
        cf = v135["clean_frames"]
        feats += list(cf["feats"])
        disp += list(cf["disp"])
        mask += list(cf["mask"])
        # NIKKOR keeps ~27%; the 5 multi-lens families share the rest equally
        # (cf["probs"] is already family-balanced and sums to 1).
        pv = np.asarray(cf["probs"], dtype=np.float64)
        if n_nik > 0:
            probs = np.concatenate([np.full(n_nik, NIKKOR_SHARE / n_nik),
                                    (1.0 - NIKKOR_SHARE) * pv])
        else:
            probs = pv.copy()
    else:
        probs = np.full(len(feats), 1.0 / max(1, len(feats)), dtype=np.float64)
    probs = probs / probs.sum()
    return dict(feats=np.stack(feats).astype(np.uint8),
                disp=np.stack(disp).astype(np.float32),
                mask=np.stack(mask).astype(np.float32), n_nikkor=n_nik,
                probs=probs)


def make_real_clean_frame_batch(rng, pool, nf: int = 8):
    idx = rng.choice(len(pool["feats"]), size=nf, p=pool["probs"])
    feats, mask, keep = sparsify_positive_frames(
        rng, pool["feats"][idx], pool["mask"][idx], 0.25)
    vt = np.full(mask.shape, 0.90, dtype=np.float32)
    vt[keep > 0.5] = 1.0                      # kept windows of sparse frames: valid 1.0
    return (torch.from_numpy(D.features_to_float(feats)).to(DEVICE),
            torch.from_numpy(pool["disp"][idx]).to(DEVICE),
            torch.from_numpy(mask).to(DEVICE),
            torch.from_numpy(vt).to(DEVICE))


def compute_real_clean_frame_loss(model, batch):
    xf, disp, mask, vt = batch
    out = model.forward_frames(xf)
    m = mask.reshape(-1) > 0.5
    zero = torch.zeros((), device=xf.device)
    if not bool(m.any()):
        return zero + 0.0 * out["quality"].sum(), dict(rcf=0.0)
    d = disp.reshape(-1)[m]
    tgt = gaussian_target(d, DEVICE)
    sc_s = out["score_single"].reshape(-1, 65)[m]
    sc_f = out["score_fused"].reshape(-1, 65)[m]
    ro_s = readout_disp_px(sc_s)
    ro_f = readout_disp_px(sc_f)
    loss = zero
    parts = {}
    for name, sc, ro, w_ro in (("a", sc_s, ro_s, 1.5), ("b", sc_f, ro_f, 2.5)):
        lmap = F.mse_loss(sc, tgt)
        lro = focus_readout_loss(ro, d).mean()
        lsh = shrinkage_penalty(ro, d)
        loss = loss + 4.0 * lmap + w_ro * lro + 0.8 * lsh
        parts[f"{name}_map"] = float(lmap)
        parts[f"{name}_ro"] = float(lro)
    l_fid = F.mse_loss(ro_f, ro_s.detach())
    loss = loss + 0.15 * l_fid
    qv = torch.full_like(d, 0.90)
    lq = F.mse_loss(out["quality"].reshape(-1)[m], qv)
    lv = F.mse_loss(out["valid"].reshape(-1)[m], vt.reshape(-1)[m])
    loss = loss + 0.5 * lq + 0.5 * lv
    parts.update(fidelity=float(l_fid), quality=float(lq), valid=float(lv))
    return loss, parts


# period-20 interleave (v4, occlusion-heavy): frame 3 (15%), real_clean_frame 2
# (10%), v135 enc 4 (20%), v135 bokeh_neg 2 (10%), v135 clean 2 (10%), and 7
# NIKKOR window/real_window/reject_window/reject_frame slots (35%).
_V135_SLOTS = {1: "v135_enc_frame", 6: "v135_enc_frame", 11: "v135_enc_frame",
               16: "v135_enc_frame", 3: "v135_bokeh_neg", 13: "v135_bokeh_neg",
               4: "v135_clean", 14: "v135_clean",
               8: "real_clean_frame", 18: "real_clean_frame"}
_NIKON_SLOTS = {0: "reject_frame", 10: "reject_window", 5: "real_window",
                15: "real_window", 2: "window", 9: "window", 19: "window",
                7: "frame", 12: "frame", 17: "frame"}


def _make_training_step(step, rng, aug, reject_pool, real_pool=None, v135=None,
                        real_frame_pool=None):
    """Return (kind, batch) with interleaved quality/validity calibration."""
    if v135 is not None:
        slot = step % 20
        kind = _V135_SLOTS.get(slot)
        if kind == "real_clean_frame":
            if real_frame_pool is not None and len(real_frame_pool["feats"]) > 0:
                return kind, make_real_clean_frame_batch(rng, real_frame_pool, 8)
            return "frame", make_frame_batch(rng, aug, 8)
        if kind == "v135_clean":
            return kind, make_v135_clean_batch(rng, v135["clean"], 128,
                                                v135["clean_probs"])
        if kind == "v135_enc_frame":
            return kind, make_v135_enc_batch(rng, v135["enc"], 8)
        if kind == "v135_bokeh_neg" and len(v135["bokeh"]["feats"]) > 0:
            return kind, make_v135_bokeh_batch(rng, v135["bokeh"], 8)
        kind = _NIKON_SLOTS.get(slot, "window")
        if kind == "reject_frame" and reject_pool is not None:
            return kind, make_reject_frame_batch(rng, reject_pool, 8)
        if kind == "reject_window" and reject_pool is not None:
            return kind, make_reject_window_batch(rng, reject_pool, 128)
        if kind == "real_window" and real_pool is not None:
            return kind, make_real_clean_batch(rng, real_pool, 128)
        if kind in ("window", "real_window", "reject_window"):
            return "window", make_window_batch(rng, aug, 128)
        return "frame", make_frame_batch(rng, aug, 8)
    if reject_pool is not None and step % 10 == 0:
        return "reject_frame", make_reject_frame_batch(rng, reject_pool, 8)
    if reject_pool is not None and step % 10 == 5:
        return "reject_window", make_reject_window_batch(rng, reject_pool, 128)
    if real_pool is not None and step % 8 == 2:
        return "real_window", make_real_clean_batch(rng, real_pool, 128)
    if step % 2 == 0:
        return "window", make_window_batch(rng, aug, 128)
    return "frame", make_frame_batch(rng, aug, 8)


def compute_step_loss(model, kind, batch):
    if kind == "v135_clean":
        return compute_losses(model, "window", batch)
    if kind == "real_clean_frame":
        return compute_real_clean_frame_loss(model, batch)
    if kind == "v135_enc_frame":
        return compute_enc_frame_loss(model, batch)
    if kind == "v135_bokeh_neg":
        return compute_bokeh_neg_loss(model, batch)
    if kind == "reject_window":
        x, qt = batch
        _sc, q, _feat = model.forward_stage_a(x)
        lq = F.mse_loss(q, qt)
        return lq, dict(reject_quality=float(lq))
    if kind == "reject_frame":
        xf, qt, vt = batch
        out = model.forward_frames(xf)
        lq = F.mse_loss(out["quality"], qt)
        lv = F.mse_loss(out["valid"], vt)
        loss = lq + lv
        return loss, dict(reject_q=float(lq), reject_valid=float(lv))
    return compute_losses(model, kind, batch)


def train_fp32(model, aug, steps: int, lr: float, seed: int = 1234,
               reject_pool=None, real_pool=None, v135=None,
               real_frame_pool=None):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    t0 = time.time()
    last = {}
    for step in range(steps):
        if step == int(steps * 0.75):
            for g in opt.param_groups:
                g["lr"] = lr * 0.25
        opt.zero_grad()
        kind, batch = _make_training_step(step, rng, aug, reject_pool,
                                          real_pool, v135, real_frame_pool)
        loss, parts = compute_step_loss(model, kind, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        last = parts
        if step % 250 == 0 or step == steps - 1:
            print(f"[FP32] step {step:4d}/{steps} loss {loss.item():.4f} "
                  f"{ {k: round(v, 4) for k, v in parts.items()} } "
                  f"t={time.time()-t0:.1f}s", flush=True)
    return last


def train_qat(model, aug, steps: int, lr: float, seed: int = 5678,
              reject_pool=None, real_pool=None, v135=None,
              real_frame_pool=None):
    assert model.qat
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    t0 = time.time()
    last = {}
    for step in range(steps):
        if step == int(steps * 0.75):
            for g in opt.param_groups:
                g["lr"] = lr * 0.25
        opt.zero_grad()
        kind, batch = _make_training_step(step, rng, aug, reject_pool,
                                          real_pool, v135, real_frame_pool)
        loss, parts = compute_step_loss(model, kind, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        last = parts
        if step % 250 == 0 or step == steps - 1:
            print(f"[QAT ] step {step:4d}/{steps} loss {loss.item():.4f} "
                  f"{ {k: round(v, 4) for k, v in parts.items()} } "
                  f"t={time.time()-t0:.1f}s", flush=True)
    return last


# ---------------------------------------------------------------------------
# Export / parity vector helpers
# ---------------------------------------------------------------------------
def build_calibration_tensor(ds: D.Z8NPDDataset, aug: D.Z8NPDAugmenter,
                             n: int = 1024, v135=None, n_frames: int = 32):
    """Returns (calib_x [n,4,65], calib_frames [n_frames,16,4,65]).

    calib_x: 60% NIKKOR 24-70/2.8 S (half real, half augmented) + 40% Viltrox
    135/1.8 (clean / enc_d3 / bokeh_neg) when v135 pools are given.
    calib_frames: mix of NIKKOR real/branch frames + Viltrox clean / enc_d3 /
    bokeh_neg frames (used to calibrate fuse1's activation exponent)."""
    rng = np.random.default_rng(2025)
    fs = []
    n_v = int(round(n * 0.4)) if v135 is not None else 0
    n_nik = n - n_v
    train_clean = [w for w in ds.train_windows() if w.is_clean]
    # half real windows (diverse modes/sources), half freshly augmented
    for i in range(n_nik // 2):
        w = train_clean[int(rng.integers(0, len(train_clean)))]
        fs.append(D.normalize_window_features(w.L, w.R))
    for i in range(n_nik - n_nik // 2):
        s = aug.sample_window(rng)
        fs.append(s["features"])
    if v135 is not None:
        n_clean = n_v * 4 // 10
        n_enc = n_v * 4 // 10
        n_bok = n_v - n_clean - n_enc
        cf, cm, _cd = v135["clean"]
        for _ in range(n_clean):
            j = int(rng.integers(0, len(cf)))
            fs.append(cf[j] if rng.random() < 0.5 else cm[j])
        ef = v135["enc"]["feats"]
        em = v135["enc"]["mask"]
        for _ in range(n_enc):
            j = int(rng.integers(0, len(ef)))
            ws = np.flatnonzero(em[j] > 0.5)
            k = int(rng.choice(ws)) if len(ws) else int(rng.integers(0, 16))
            fs.append(ef[j, k])
        bf = v135["bokeh"]["feats"]
        for _ in range(n_bok):
            if len(bf):
                fs.append(bf[int(rng.integers(0, len(bf))), int(rng.integers(0, 16))])
            else:
                fs.append(cf[int(rng.integers(0, len(cf)))])
    calib_x = torch.from_numpy(D.features_to_float(np.stack(fs))).to(DEVICE)

    # ---- 16-window calibration frames (for fuse1/fuse2 exponents) ---------
    frames = []
    train_frames = list(ds.train_frames())
    n_real = 4 if v135 is not None else n_frames // 2
    for _ in range(n_real):
        fr = train_frames[int(rng.integers(0, len(train_frames)))]
        frames.append(feats_of_frame(fr))
    n_aug = (4 if v135 is not None else n_frames - n_real)
    for _ in range(n_aug):
        frames.append(aug.sample_branch_frame(rng)["features"])
    if v135 is not None:
        per = (n_frames - len(frames)) // 3
        pools = [("clean_frames", None), ("enc", None), ("bokeh", None)]
        counts = [per, per, n_frames - len(frames) - 2 * per]
        for (key, _), cnt in zip(pools, counts):
            pf = v135[key]["feats"] if key in v135 else []
            for _ in range(cnt):
                if len(pf):
                    frames.append(np.asarray(pf[int(rng.integers(0, len(pf)))]))
                else:
                    fr = train_frames[int(rng.integers(0, len(train_frames)))]
                    frames.append(feats_of_frame(fr))
    calib_frames = torch.from_numpy(
        D.features_to_float(np.stack(frames).astype(np.uint8))).to(DEVICE)
    return calib_x, calib_frames


def save_export_npz(exp: dict, path: pathlib.Path):
    np.save(path, exp, allow_pickle=True)


def load_export_npz(path: pathlib.Path) -> dict:
    return np.load(path, allow_pickle=True).item()


def write_parity_vectors(path: pathlib.Path, frames, exp: dict):
    """Binary parity vectors: 16 held-out real Z 8 4x4 frames + Python refs.

    Layout (little-endian):
      char[8]  magic = "Z8NPDPV1"
      u32 n_frames=16, u32 n_win=16, u32 n_lag=65, u32 n_feat=4
      per frame:
        u32 source_id (0=gen1, 1=batch2)
        u32 file_idx, u32 frame_idx, u32 reserved
        i32 L[16][65]
        i32 R[16][65]
        u8  q7[16][4][65]
        u8  score_single[16][65]
        u8  quality[16]
        u8  score_fused[16][65]
        u8  valid[16]
        i32 disp_single_q8[16]
        i32 disp_fused_q8[16]
    """
    assert len(frames) == 16
    with path.open("wb") as f:
        f.write(b"Z8NPDPV1")
        f.write(np.array([16, 16, 65, 4], dtype="<u4").tobytes())
        refs = []
        for fr in frames:
            src_id = 0 if fr.source == "gen1" else 1
            f.write(np.array([src_id, fr.file_idx, fr.frame_idx, 0],
                             dtype="<u4").tobytes())
            L = np.stack([w.L for w in fr.windows]).astype("<i4")
            R = np.stack([w.R for w in fr.windows]).astype("<i4")
            f.write(L.tobytes())
            f.write(R.tobytes())
            feats = np.stack([D.normalize_window_features(w.L, w.R)
                              for w in fr.windows]).astype(np.uint8)
            ref = infer_frame_int8(feats, exp)
            refs.append(ref)
            f.write(feats.tobytes())
            f.write(ref["score_single"].astype(np.uint8).tobytes())
            f.write(ref["quality"].astype(np.uint8).tobytes())
            f.write(ref["score_fused"].astype(np.uint8).tobytes())
            f.write(ref["valid"].astype(np.uint8).tobytes())
            f.write(ref["disp_single_q8"].astype("<i4").tobytes())
            f.write(ref["disp_fused_q8"].astype("<i4").tobytes())
    return refs


def select_parity_frames(ds: D.Z8NPDDataset):
    """Deterministic 16 held-out frames (8 gen1 + 8 batch2)."""
    out = []
    for src, frames_fn in [("gen1", ds.test_frames_gen1),
                           ("batch2", ds.test_frames_batch2)]:
        frames = frames_fn()
        # spread across files 18..23: one frame from each file + two extras
        picks = []
        for fi in range(18, 24):
            cand = [fr for fr in frames if fr.file_idx == fi]
            if cand:
                picks.append(cand[0])
        picks.append(frames[2])
        picks.append(frames[5])
        out.extend(picks[:8])
    assert len(out) == 16
    return out


# ---------------------------------------------------------------------------
# Exact integer inference helpers for evaluation
# ---------------------------------------------------------------------------
def feats_of_frame(fr) -> np.ndarray:
    return np.stack([D.normalize_window_features(w.L, w.R)
                     for w in fr.windows]).astype(np.uint8)


def infer_frame_cached(fr, exp: dict, feats: np.ndarray | None = None) -> dict:
    if feats is None:
        feats = feats_of_frame(fr)
    return infer_frame_int8(feats, exp)


def err_stats(err: np.ndarray) -> dict:
    e = np.asarray(err, dtype=np.float64)
    a = np.abs(e)
    if a.size == 0:
        return dict(n=0, mae=None, rmse=None, p95=None, bias=None, median_ae=None)
    return dict(
        n=int(a.size),
        mae_px=float(a.mean()),
        rmse_px=float(np.sqrt(np.mean(e * e))),
        p95_px=float(np.percentile(a, 95)),
        median_ae_px=float(np.median(a)),
        bias_px=float(e.mean()),
    )


def sign_acc(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    nz = np.abs(gt) > 1e-9
    if np.any(nz):
        acc = float(np.mean(np.sign(pred[nz]) == np.sign(gt[nz])))
    else:
        acc = None
    zero = ~nz
    zero_ok = None
    if np.any(zero):
        zero_ok = float(np.mean(np.abs(pred[zero]) < 0.5))
    return dict(exact_sign_acc_nonzero=acc,
                near_zero_frac_abs_lt_0p5px=zero_ok,
                n_nonzero=int(nz.sum()), n_zero=int(zero.sum()))


# ---------------------------------------------------------------------------
# Suite 1 + Suite 2: held-out real frames (reuse one inference pass)
# ---------------------------------------------------------------------------
def evaluate_heldout_suites(ds: D.Z8NPDDataset, exp: dict):
    test_frames = ds.test_frames()
    frame_cache = []
    for fr in test_frames:
        feats = feats_of_frame(fr)
        out = infer_frame_cached(fr, exp, feats)
        frame_cache.append(dict(frame=fr, feats=feats, out=out))

    split_sources = {
        "gen1": {"gen1"},
        "batch2": {"batch2"},
        "combined": {"gen1", "batch2"},
    }
    suite1 = {}
    suite2 = {}
    for split, srcs in split_sources.items():
        entries = [c for c in frame_cache if c["frame"].source in srcs]
        # ---- suite 1: clean accepted windows ----------------------------
        cl_gt = []
        cl_single = []
        cl_fused = []
        cl_class = []
        cl_q = []
        cl_v = []
        n_all = 0
        n_clean = 0
        for c in entries:
            fr, feats, out = c["frame"], c["feats"], c["out"]
            for i, w in enumerate(fr.windows):
                n_all += 1
                if not w.is_clean:
                    continue
                n_clean += 1
                gt = float(w.gt_disp_px)
                cl_gt.append(gt)
                cl_single.append(float(out["disp_single_q8"][i]) / 256.0)
                cl_fused.append(float(out["disp_fused_q8"][i]) / 256.0)
                cd = D.classical_disp_from_features(feats[i])
                cl_class.append(np.nan if cd is None else float(cd))
                cl_q.append(int(out["quality"][i]))
                cl_v.append(int(out["valid"][i]))
        gt = np.array(cl_gt)
        single = np.array(cl_single)
        fused = np.array(cl_fused)
        classical = np.array(cl_class)
        valid_class = ~np.isnan(classical)
        s1 = dict(
            n_windows_total=n_all,
            n_clean=n_clean,
            nikon_stock_rejection_rate=float(1.0 - n_clean / max(1, n_all)),
            nikon_stock_rejection_rate_all_windows=float(1.0 - n_clean / max(1, n_all)),
            methods={
                "nikon_stock_disparity_q8": {
                    **err_stats(np.zeros_like(gt)),
                    **sign_acc(gt, gt),
                    "note": "reference label on accepted mode2/4 D<3 windows (MAE=0 by definition)",
                    "coverage_clean": 1.0,
                },
                "classical_1valley_argmin": {
                    **err_stats(classical[valid_class] - gt[valid_class]),
                    **sign_acc(classical[valid_class], gt[valid_class]),
                    "n_valid_pred": int(valid_class.sum()),
                },
                "z8npdnet16_single_int8": {
                    **err_stats(single - gt),
                    **sign_acc(single, gt),
                    "mean_quality_u8": float(np.mean(cl_q)),
                    "mean_valid_u8": float(np.mean(cl_v)),
                    "valid_rate_u8_ge128": float(np.mean(np.array(cl_v) >= 128)),
                },
                "z8npdnet16_fused_int8": {
                    **err_stats(fused - gt),
                    **sign_acc(fused, gt),
                    "mean_quality_u8": float(np.mean(cl_q)),
                    "mean_valid_u8": float(np.mean(cl_v)),
                    "valid_rate_u8_ge128": float(np.mean(np.array(cl_v) >= 128)),
                },
            },
        )
        suite1[split] = s1

        # ---- suite 2: Nikon-rejected rescue ----------------------------
        rej_info = {
            "nikon_stock_disparity_q8": dict(
                coverage=0.0, covered_count=0,
                agreement_rate_lt2px=None, rescue_success_rate=None,
                note="Nikon rejects all these windows (D==3 / mode 0 fallback)"),
            "classical_1valley_argmin": dict(covered=[], agreed=[]),
            "z8npdnet16_single_int8": dict(covered=[], agreed=[], cov_q=[], cov_both=[], qs=[], vs=[]),
            "z8npdnet16_fused_int8": dict(covered=[], agreed=[], cov_q=[], cov_both=[], qs=[], vs=[]),
        }
        n_rej = 0
        n_rej_ref = 0
        n_frames_no_ref = 0
        rej_modes = {}
        for c in entries:
            fr, feats, out = c["frame"], c["feats"], c["out"]
            clean_gts = [w.gt_disp_px for w in fr.windows if w.is_clean]
            if clean_gts:
                ref_med = float(np.median(clean_gts))
            else:
                ref_med = None
                n_frames_no_ref += 1
            for i, w in enumerate(fr.windows):
                if w.is_clean:
                    continue
                n_rej += 1
                rej_modes[f"mode{w.mode}_D{w.state_D}"] = rej_modes.get(f"mode{w.mode}_D{w.state_D}", 0) + 1
                if ref_med is not None:
                    n_rej_ref += 1
                cd = D.classical_disp_from_features(feats[i])
                if cd is not None:
                    rej_info["classical_1valley_argmin"]["covered"].append(ref_med is not None)
                    if ref_med is not None:
                        rej_info["classical_1valley_argmin"]["agreed"].append(abs(cd - ref_med) < 2.0)
                for mname, disp_arr in [
                    ("z8npdnet16_single_int8", "disp_single_q8"),
                    ("z8npdnet16_fused_int8", "disp_fused_q8"),
                ]:
                    pred = float(out[disp_arr][i]) / 256.0
                    qv = int(out["quality"][i])
                    vv = int(out["valid"][i])
                    cov_v = vv >= 128
                    cov_q = qv >= 128
                    cov_both = cov_v and cov_q
                    d = rej_info[mname]
                    d["qs"].append(qv)
                    d["vs"].append(vv)
                    d["covered"].append(ref_med is not None and cov_v)
                    d["cov_q"].append(ref_med is not None and cov_q)
                    d["cov_both"].append(ref_med is not None and cov_both)
                    if ref_med is not None and cov_v:
                        d["agreed"].append(abs(pred - ref_med) < 2.0)
        methods2 = {"nikon_stock_disparity_q8": rej_info["nikon_stock_disparity_q8"]}
        for mname in ["classical_1valley_argmin", "z8npdnet16_single_int8", "z8npdnet16_fused_int8"]:
            d = rej_info[mname]
            covered_with_ref = d["covered"]
            covered_count_all = None
            if mname.startswith("z8npd"):
                n_cov = int(np.sum([v for v in d["covered"]], dtype=int))  # with ref only
                # coverage over all rejected windows: recompute from paired arrays below
                coverage = float(np.sum(d["covered"]) / max(1, n_rej_ref)) if n_rej_ref else None
                agreement = float(np.mean(d["agreed"])) if d["agreed"] else None
                success = float(np.sum(d["agreed"]) / max(1, n_rej_ref)) if n_rej_ref else None
                methods2[mname] = dict(
                    coverage=coverage,
                    covered_with_ref=int(np.sum(d["covered"])),
                    n_rejected_with_ref=n_rej_ref,
                    agreement_rate_lt2px=agreement,
                    rescue_success_rate=success,
                    coverage_quality_u8_ge128=float(np.sum(d["cov_q"]) / max(1, n_rej_ref)) if n_rej_ref else None,
                    coverage_both_valid_and_quality=float(np.sum(d["cov_both"]) / max(1, n_rej_ref)) if n_rej_ref else None,
                    mean_quality_u8=float(np.mean(d["qs"])) if d["qs"] else None,
                    mean_valid_u8=float(np.mean(d["vs"])) if d["vs"] else None,
                )
            else:
                coverage = float(np.sum(d["covered"]) / max(1, n_rej_ref)) if n_rej_ref else None
                agreement = float(np.mean(d["agreed"])) if d["agreed"] else None
                success = float(np.sum(d["agreed"]) / max(1, n_rej_ref)) if n_rej_ref else None
                methods2[mname] = dict(
                    coverage=coverage,
                    covered_with_ref=int(np.sum(d["covered"])),
                    n_rejected_with_ref=n_rej_ref,
                    agreement_rate_lt2px=agreement,
                    rescue_success_rate=success,
                )
        suite2[split] = dict(
            n_rejected=n_rej,
            n_rejected_with_ref=n_rej_ref,
            frames_without_nikon_valid_reference=n_frames_no_ref,
            rejected_breakdown=rej_modes,
            methods=methods2,
        )
    return suite1, suite2, frame_cache


FOCUS_BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0),
              (5.0, 15.0), (15.0, 35.0)]


def focus_lock_diagnostics(frame_cache) -> dict:
    """MAE / mean signed bias (pred - gt) by |gt| bin on held-out clean windows."""
    result = {}
    for split, srcs in [("gen1", {"gen1"}), ("batch2", {"batch2"}),
                        ("combined", {"gen1", "batch2"})]:
        result[split] = {}
        for method, key in [("z8npdnet16_single_int8", "disp_single_q8"),
                            ("z8npdnet16_fused_int8", "disp_fused_q8")]:
            pairs = [(float(w.gt_disp_px), float(c["out"][key][i]) / 256.0)
                     for c in frame_cache if c["frame"].source in srcs
                     for i, w in enumerate(c["frame"].windows) if w.is_clean]
            gt = np.array([p[0] for p in pairs])
            err = np.array([p[1] for p in pairs]) - gt

            def stats(m):
                n = int(m.sum())
                return dict(n=n,
                            mae_px=float(np.abs(err[m]).mean()) if n else None,
                            bias_px=float(err[m].mean()) if n else None)

            ag = np.abs(gt)
            d = {f"[{lo:g},{hi:g})": stats((ag >= lo) & (ag < hi))
                 for lo, hi in FOCUS_BINS}
            d["[0,2)"] = stats(ag < 2.0)
            d["pos_gt0p5_bias"] = stats(gt > 0.5)["bias_px"]
            d["neg_lt_m0p5_bias"] = stats(gt < -0.5)["bias_px"]
            result[split][method] = d
    return result


# ---------------------------------------------------------------------------
# Suite 3: real-curve 4x4 branch occlusion stress
# ---------------------------------------------------------------------------
def make_stress_frames(clean_windows, n_frames: int, seed: int):
    rng = np.random.default_rng(seed)
    gts_all = np.array([w.gt_disp_px for w in clean_windows])
    lo = float(np.clip(gts_all.min() - 2.0, -26.0, 26.0))
    hi = float(np.clip(gts_all.max() + 2.0, -26.0, 26.0))
    if hi - lo < 8.0:
        hi = min(30.0, lo + 8.0)
    frames = []
    for _ in range(n_frames):
        d_subj = float(rng.uniform(lo, hi))
        # pick branch disparity >=4 px away and inside [-30,30]
        sign = 1.0 if rng.random() < 0.5 else -1.0
        d_branch = None
        for _try in range(12):
            delta = float(rng.uniform(4.0, 18.0))
            cand = d_subj + sign * delta
            if -30.0 <= cand <= 30.0:
                d_branch = cand
                break
        if d_branch is None:
            delta = 4.0
            cand = d_subj + sign * delta
            if not (-30.0 <= cand <= 30.0):
                cand = d_subj - sign * delta
            d_branch = float(np.clip(cand, -30.0, 30.0))
            if abs(d_branch - d_subj) < 4.0:
                d_branch = float(np.clip(d_subj + (4.0 if d_subj < 0 else -4.0), -30.0, 30.0))

        n_occ = int(rng.integers(2, 8))
        occ_idx = set(rng.choice(16, size=n_occ, replace=False).tolist())
        feats = np.zeros((16, 4, 65), dtype=np.uint8)
        for i in range(16):
            # subject window: held-out clean real curve shifted to d_subj
            w = clean_windows[int(rng.integers(0, len(clean_windows)))]
            s = 0.5 * (d_subj - float(w.gt_disp_px))
            Ls, _Rrevs, Rs = D.shift_pair_float(w.L, w.R, s, 0.0)
            Li, Ri = D._snap_curves_int(Ls, Rs)
            f_subj = D.normalize_window_features(Li, Ri)
            if i not in occ_idx:
                feats[i] = f_subj
            else:
                wb = clean_windows[int(rng.integers(0, len(clean_windows)))]
                sb = 0.5 * (d_branch - float(wb.gt_disp_px))
                Lb, _Rbr, Rb = D.shift_pair_float(wb.L, wb.R, sb, 0.0)
                Lbi, Rbi = D._snap_curves_int(Lb, Rb)
                f_br = D.normalize_window_features(Lbi, Rbi)
                bw = float(rng.uniform(0.5625, 0.75))
                for ch in (0, 1):
                    q7, mask = D.blend_normalized_curves(
                        f_subj[ch], f_subj[2 + ch],
                        f_br[ch], f_br[2 + ch], branch_weight=bw)
                    feats[i, ch] = q7
                    feats[i, 2 + ch] = mask
        frames.append(dict(features=feats, d_subj=d_subj,
                           d_branch=d_branch, occluded=occ_idx))
    return frames


def evaluate_suite3(ds: D.Z8NPDDataset, exp: dict):
    clean_by_src = {
        "gen1": [w for w in ds.test_windows_gen1() if w.is_clean],
        "batch2": [w for w in ds.test_windows_batch2() if w.is_clean],
        "combined": [w for w in ds.test_windows() if w.is_clean],
    }
    out = {}
    for s_i, (split, clean) in enumerate(clean_by_src.items()):
        n_frames = 32 if split != "combined" else 64
        frames = make_stress_frames(clean, n_frames, seed=3000 + s_i)
        occ_errors = {m: [] for m in ["classical_1valley_argmin",
                                      "z8npdnet16_single_int8",
                                      "z8npdnet16_fused_int8"]}
        occ_branch_trap = {m: [] for m in occ_errors}
        occ_v = []
        occ_q = []
        cl_v = []
        cl_q = []
        paired_win_cls = {m: [] for m in ["z8npdnet16_single_int8", "z8npdnet16_fused_int8"]}
        fused_vs_single = []
        n_occ = 0
        n_clean_w = 0
        for fr in frames:
            feats = fr["features"]
            out_fr = infer_frame_int8(feats, exp)
            d_subj = fr["d_subj"]
            d_branch = fr["d_branch"]
            for i in range(16):
                cls = D.classical_disp_from_features(feats[i])
                p_cls = np.nan if cls is None else float(cls)
                p_s = float(out_fr["disp_single_q8"][i]) / 256.0
                p_f = float(out_fr["disp_fused_q8"][i]) / 256.0
                preds = {
                    "classical_1valley_argmin": p_cls,
                    "z8npdnet16_single_int8": p_s,
                    "z8npdnet16_fused_int8": p_f,
                }
                if i in fr["occluded"]:
                    n_occ += 1
                    errs = {}
                    for m, p in preds.items():
                        e = abs(p - d_subj)
                        errs[m] = e
                        occ_errors[m].append(e)
                        trap = (not np.isnan(p)) and (abs(p - d_branch) < abs(p - d_subj))
                        occ_branch_trap[m].append(bool(trap))
                    for m in paired_win_cls:
                        if not np.isnan(p_cls):
                            paired_win_cls[m].append(bool(errs[m] < errs["classical_1valley_argmin"]))
                    fused_vs_single.append(bool(errs["z8npdnet16_fused_int8"] < errs["z8npdnet16_single_int8"]))
                    occ_v.append(int(out_fr["valid"][i]))
                    occ_q.append(int(out_fr["quality"][i]))
                else:
                    n_clean_w += 1
                    cl_v.append(int(out_fr["valid"][i]))
                    cl_q.append(int(out_fr["quality"][i]))
        methods = {}
        for m in occ_errors:
            e = np.array(occ_errors[m], dtype=np.float64)
            methods[m] = dict(
                mae_occluded_px=float(np.mean(e)) if e.size else None,
                rmse_occluded_px=float(np.sqrt(np.mean(e * e))) if e.size else None,
                median_ae_occluded_px=float(np.median(e)) if e.size else None,
                p95_occluded_px=float(np.percentile(e, 95)) if e.size else None,
                branch_trap_rate=float(np.mean(occ_branch_trap[m])) if e.size else None,
                subject_recovery_rate_lt2px=float(np.mean(e < 2.0)) if e.size else None,
            )
            if m in paired_win_cls:
                methods[m]["win_rate_vs_classical_1valley"] = (
                    float(np.mean(paired_win_cls[m])) if paired_win_cls[m] else None)
        occ_v = np.array(occ_v)
        cl_v = np.array(cl_v)
        out[split] = dict(
            n_frames=len(frames),
            n_windows=len(frames) * 16,
            n_occluded=n_occ,
            n_clean_frames_windows=n_clean_w,
            d_subj_range=[float(clean_gt_min) for clean_gt_min in
                          [np.min([w.gt_disp_px for w in clean]),
                           np.max([w.gt_disp_px for w in clean])]],
            nikon_stock=dict(
                available=False,
                rejection_rate=1.0,
                note="synthetic blended double-valley curves are not hardware-produced; Nikon stock has no subject-consensus override"),
            methods=methods,
            fused_win_rate_vs_single=float(np.mean(fused_vs_single)) if fused_vs_single else None,
            model_validity=dict(
                occluded_valid_rate_u8_ge128=float(np.mean(occ_v >= 128)) if occ_v.size else None,
                clean_valid_rate_u8_ge128=float(np.mean(cl_v >= 128)) if cl_v.size else None,
                occluded_detection_true_positive=float(np.mean(occ_v < 128)) if occ_v.size else None,
                clean_detection_true_negative=float(np.mean(cl_v >= 128)) if cl_v.size else None,
                validity_accuracy_at_128=float(
                    (np.sum(occ_v < 128) + np.sum(cl_v >= 128))
                    / max(1, occ_v.size + cl_v.size)),
                mean_quality_u8_occluded=float(np.mean(occ_q)) if occ_q else None,
                mean_quality_u8_clean=float(np.mean(cl_q)) if cl_q else None,
            ),
        )
    return out


# ---------------------------------------------------------------------------
# Suite 4: low-light / high-noise stress
# ---------------------------------------------------------------------------
def evaluate_suite4(ds: D.Z8NPDDataset, exp: dict):
    all_frames = ds.test_frames()
    # flatten window-level records crossing each noise level once
    per_level = {lvl: {"gen1": [], "batch2": [], "combined": []} for lvl in NOISE_LEVELS}
    for li, lvl in enumerate(NOISE_LEVELS):
        for f_i, fr in enumerate(all_frames):
            feats = np.empty((16, 4, 65), dtype=np.uint8)
            for i, w in enumerate(fr.windows):
                seed = 100000 + li * 10000 + f_i * 16 + i
                feats[i] = D.make_noisy_features(w.L, w.R, lvl, seed=seed)
            out = infer_frame_int8(feats, exp)
            for i, w in enumerate(fr.windows):
                if not w.is_clean:
                    continue
                gt = float(w.gt_disp_px)
                p_s = float(out["disp_single_q8"][i]) / 256.0
                p_f = float(out["disp_fused_q8"][i]) / 256.0
                cd = D.classical_disp_from_features(feats[i])
                rec = (gt, p_s, p_f, np.nan if cd is None else float(cd))
                per_level[lvl]["combined"].append(rec)
                per_level[lvl][w.source].append(rec)
    result = {split: {} for split in ["gen1", "batch2", "combined"]}
    for split in result:
        per_lvl = {}
        for lvl in NOISE_LEVELS:
            recs = per_level[lvl][split]
            gt = np.array([r[0] for r in recs])
            ps = np.array([r[1] for r in recs])
            pf = np.array([r[2] for r in recs])
            pc = np.array([r[3] for r in recs])
            okc = ~np.isnan(pc)
            per_lvl[str(lvl)] = dict(
                n_windows=int(len(gt)),
                methods={
                    "classical_1valley_argmin": err_stats(pc[okc] - gt[okc]),
                    "z8npdnet16_single_int8": err_stats(ps - gt),
                    "z8npdnet16_fused_int8": err_stats(pf - gt),
                },
                nikon_stock=dict(
                    available=False,
                    note="hardware curve noise stress is synthetic; Nikon labels are the clean reference"),
            )
        # aggregate MAE across levels
        agg = {}
        for m in ["classical_1valley_argmin", "z8npdnet16_single_int8",
                  "z8npdnet16_fused_int8"]:
            vals = [per_lvl[str(l)]["methods"][m]["mae_px"] for l in NOISE_LEVELS]
            agg[m] = float(np.mean(vals)) if all(v is not None for v in vals) else None
        result[split] = dict(levels=per_lvl,
                             mean_mae_across_noise_levels=agg)
    return result


# ---------------------------------------------------------------------------
# Suite 5: full -32..+32 px shifted real-curve symmetry test
# ---------------------------------------------------------------------------
def evaluate_suite5(ds: D.Z8NPDDataset, exp: dict):
    clean = [w for w in ds.test_windows() if w.is_clean]
    n_frames = len(clean) // 16
    dropped = len(clean) - n_frames * 16
    # records per split per method per target
    rec = {split: {m: [] for m in ["classical_1valley_argmin",
                                   "z8npdnet16_single_int8",
                                   "z8npdnet16_fused_int8"]}
           for split in ["gen1", "batch2", "combined"]}
    target_list = []
    for t_i, target in enumerate(SYMMETRY_TARGETS):
        target = float(target)
        target_list.append(target)
        for f_i in range(n_frames):
            win_group = clean[f_i * 16:(f_i + 1) * 16]
            feats = np.empty((16, 4, 65), dtype=np.uint8)
            for j, w in enumerate(win_group):
                s = 0.5 * (target - float(w.gt_disp_px))
                Ls, _Rr, Rs = D.shift_pair_float(w.L, w.R, s, 0.0)
                Li, Ri = D._snap_curves_int(Ls, Rs)
                feats[j] = D.normalize_window_features(Li, Ri)
            out = infer_frame_int8(feats, exp)
            for j, w in enumerate(win_group):
                p_s = float(out["disp_single_q8"][j]) / 256.0
                p_f = float(out["disp_fused_q8"][j]) / 256.0
                cd = D.classical_disp_from_features(feats[j])
                p_c = np.nan if cd is None else float(cd)
                for split in (["combined"] if w.source not in ("gen1", "batch2")
                              else [w.source, "combined"]):
                    rec[split]["classical_1valley_argmin"].append((target, p_c - target))
                    rec[split]["z8npdnet16_single_int8"].append((target, p_s - target))
                    rec[split]["z8npdnet16_fused_int8"].append((target, p_f - target))

    def bin_stats(arr):
        arr = np.asarray(arr, dtype=np.float64)
        tgt = arr[:, 0]
        err = arr[:, 1]
        ok = ~np.isnan(err)
        tgt = tgt[ok]
        err = err[ok]
        out = {}
        bins = {
            "negative": tgt < -0.5,
            "zero": np.abs(tgt) <= 0.5,
            "positive": tgt > 0.5,
        }
        for bname, mask in bins.items():
            e = err[mask]
            g = tgt[mask]
            if e.size == 0:
                out[bname] = dict(n=0, mae_px=None, bias_px=None)
            else:
                out[bname] = err_stats(e) | dict(
                    sign_acc_nonzero=(float(np.mean(np.sign(e + g) == np.sign(g)))
                                      if np.any(g != 0) else None))
        out["all"] = err_stats(err)
        out["symmetry_max_abs_bin_bias_px"] = max(
            [abs(out[b]["bias_px"]) for b in ["negative", "zero", "positive"]
             if out[b]["bias_px"] is not None] or [0.0])
        return out

    result = {}
    for split in rec:
        methods = {}
        for m in rec[split]:
            methods[m] = bin_stats(rec[split][m])
        result[split] = dict(
            n_source_clean_windows=len(clean),
            n_frames_used=n_frames,
            dropped_remainder_windows=dropped,
            target_grid=[float(x) for x in SYMMETRY_TARGETS],
            methods=methods,
            nikon_stock=dict(available=False,
                             note="synthetic shifted real curves; target disparity is the physical reference"),
        )
    return result


# ---------------------------------------------------------------------------
# Unseen all-red-box diagnostic (batch2/Z8NPD16.BIN)
# ---------------------------------------------------------------------------
def evaluate_redbox(ds: D.Z8NPDDataset, exp: dict):
    frames = ds.diag_frames()
    per_frame = []
    total_win = 0
    total_highconf = 0
    total_consistent = 0
    total_recovered = 0
    total_nonempty = 0
    total_inrange = 0
    frame_recovered_12 = 0
    frame_recovered_8 = 0
    nikon_accepted = 0
    for fr in frames:
        feats = feats_of_frame(fr)
        out = infer_frame_int8(feats, exp)
        fused = out["disp_fused_q8"].astype(np.float64) / 256.0
        single = out["disp_single_q8"].astype(np.float64) / 256.0
        quality = out["quality"].astype(np.int64)
        valid = out["valid"].astype(np.int64)
        med = float(np.median(fused))
        mad = float(np.median(np.abs(fused - med)))
        iqr = float(np.percentile(fused, 75) - np.percentile(fused, 25))
        high = (valid >= 128) & (quality >= 128)
        # physical range + non-empty input curve support required
        nonempty = np.array([bool(np.any(w.L != 0) or np.any(w.R != 0))
                             for w in fr.windows])
        in_range = np.abs(fused) <= 32.5
        consistent = np.abs(fused - med) <= 2.0
        recovered = high & consistent & in_range & nonempty
        cls = []
        for i, w in enumerate(fr.windows):
            if w.is_clean:
                nikon_accepted += 1
            cd = D.classical_disp_from_features(feats[i])
            cls.append(np.nan if cd is None else float(cd))
        cls = np.array(cls)
        cls_med = float(np.nanmedian(cls)) if not np.all(np.isnan(cls)) else None
        per_frame.append(dict(
            file_idx=fr.file_idx, frame_idx=fr.frame_idx,
            nikon_D3_windows=int(sum(1 for w in fr.windows if w.state_D >= 3)),
            nikon_accepted_windows=int(sum(1 for w in fr.windows if w.is_clean)),
            n_nonempty_curve_windows=int(np.sum(nonempty)),
            n_empty_curve_windows=int(16 - np.sum(nonempty)),
            fused_median_px=med,
            single_median_px=float(np.median(single)),
            classical_median_px=cls_med,
            fused_mad_px=mad,
            fused_iqr_px=iqr,
            fused_min_px=float(fused.min()),
            fused_max_px=float(fused.max()),
            n_quality_ge128=int(np.sum(quality >= 128)),
            n_valid_ge128=int(np.sum(valid >= 128)),
            n_high_conf_ge128_both=int(np.sum(high)),
            n_in_physical_range=int(np.sum(in_range)),
            n_spatially_consistent_le2px=int(np.sum(consistent)),
            n_recovered_highconf_and_consistent=int(np.sum(recovered)),
            mean_quality_u8=float(quality.mean()),
            mean_valid_u8=float(valid.mean()),
        ))
        total_win += 16
        total_highconf += int(np.sum(high))
        total_consistent += int(np.sum(consistent))
        total_recovered += int(np.sum(recovered))
        total_nonempty += int(np.sum(nonempty))
        total_inrange += int(np.sum(in_range))
        if int(np.sum(recovered)) >= 12:
            frame_recovered_12 += 1
        if int(np.sum(recovered)) >= 8:
            frame_recovered_8 += 1
    return dict(
        file="batch2/Z8NPD16.BIN",
        excluded_from_training=True,
        n_frames=len(frames),
        n_windows=total_win,
        nikon_accepted=nikon_accepted,
        nikon_rejection_rate=float(1.0 - nikon_accepted / max(1, total_win)),
        windows_with_empty_all_zero_curves=int(total_win - total_nonempty),
        windows_with_nonempty_curves=int(total_nonempty),
        high_conf_definition="valid_u8 >= 128 AND quality_u8 >= 128",
        spatial_consistency_definition="|disp_fused - frame_median(disp_fused)| <= 2.0 px",
        recovered_definition="nonempty curve input AND high_conf AND spatial consistency <=2px AND |disp_fused|<=32.5px",
        windows_quality_ge128=int(sum(f["n_quality_ge128"] for f in per_frame)),
        windows_valid_ge128=int(sum(f["n_valid_ge128"] for f in per_frame)),
        windows_high_conf=int(total_highconf),
        windows_in_physical_range=int(total_inrange),
        windows_spatially_consistent=int(total_consistent),
        windows_recovered_high_conf_and_consistent=int(total_recovered),
        frames_total=len(frames),
        frames_recovered_ge12_of16=int(frame_recovered_12),
        frames_recovered_ge8_of16=int(frame_recovered_8),
        per_frame=per_frame,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32-steps", type=int, default=6000)
    ap.add_argument("--qat-steps", type=int, default=2500)
    ap.add_argument("--lr-fp32", type=float, default=2e-3)
    ap.add_argument("--lr-qat", type=float, default=4e-4)
    ap.add_argument("--warm-start", type=str,
                    default=str(HERE.parent / "phase3_train_v3"
                                / "z8_npd_fp32_state.pt"),
                    help="FP32 state dict to warm-start Stage A from (v3 converged)")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training, load z8_npd_export.npy")
    ap.add_argument("--resume-state", type=str, default=None,
                    help="load QAT state dict and continue QAT fine-tuning")
    ap.add_argument("--skip-eval", action="store_true")
    ns = ap.parse_args(argv)

    t_start = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    print(f"device: {DEVICE}  torch={torch.__version__}", flush=True)
    ds = D.Z8NPDDataset()
    print("dataset: windows", len(ds.windows), "frames", len(ds.frames),
          "train", len(ds.train_windows()), "test", len(ds.test_windows()),
          "diag", len(ds.diag_windows()), flush=True)
    aug = D.Z8NPDAugmenter(ds.train_windows())
    print(f"augmenter: clean={len(aug.clean)} pseudo={len(aug.pseudo)}", flush=True)

    model = Z8NPDNet16().to(DEVICE)
    train_info = {}
    exp = None
    reject_pool = build_reject_pool(ds)
    real_pool = build_real_clean_pool(ds)
    v135 = None
    real_frame_pool = None
    if not ns.eval_only:
        v135 = V135.build_all_pools(D)
        real_frame_pool = build_real_clean_frame_pool(ds, v135)
        print(f"v135 pools: clean={len(v135['clean'][2])} "
              f"enc_frames={len(v135['enc']['feats'])} "
              f"bokeh_frames={len(v135['bokeh']['feats'])} "
              f"real_clean_frames={len(real_frame_pool['feats'])} "
              f"(nikkor={real_frame_pool['n_nikkor']})", flush=True)
        train_info["v135_pools"] = dict(
            clean_windows=int(len(v135["clean"][2])),
            enc_d3_frames=int(len(v135["enc"]["feats"])),
            bokeh_neg_frames=int(len(v135["bokeh"]["feats"])),
            real_clean_frames=int(len(real_frame_pool["feats"])),
            held_out_v2=sorted(V135.HELD_OUT_V2),
            held_out_v2b2=sorted(V135.HELD_OUT_V2B2))
    if ns.eval_only:
        exp_path = HERE / "z8_npd_export.npy"
        exp = load_export_npz(exp_path)
        if MANIFEST_JSON.exists():
            try:
                old_manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
                train_info = old_manifest.get("training", {})
            except Exception:
                train_info = {}
        print(f"loaded export {exp_path}", flush=True)
    else:
        model.train()
        if ns.resume_state:
            state = torch.load(ns.resume_state, map_location=DEVICE)
            model.load_state_dict(state)
            model.qat = True
            model.eval()
            print(f"resumed QAT state from {ns.resume_state}", flush=True)
            t0 = time.time()
            qat_last = train_qat(model, aug, ns.qat_steps, ns.lr_qat,
                                 reject_pool=reject_pool,
                                 real_pool=real_pool, v135=v135,
                                 real_frame_pool=real_frame_pool)
            torch.save(model.state_dict(), QAT_STATE)
            train_info["resumed_from"] = str(ns.resume_state)
            train_info["qat_finetune_steps"] = ns.qat_steps
            train_info["qat_last_losses"] = qat_last
            print(f"QAT resume training done in {time.time()-t0:.1f}s", flush=True)
        else:
            init_path = pathlib.Path(ns.warm_start)
            if not init_path.exists():
                init_path = HERE / "v1_fp32_init.pt"
            if init_path.exists():
                state = torch.load(init_path, map_location=DEVICE)
                msd = model.state_dict()
                stage_a = ("conv1", "conv2", "conv3", "score", "qual")
                keep = {k: v for k, v in state.items()
                        if k.split(".")[0] in stage_a and k in msd
                        and msd[k].shape == v.shape}
                res = model.load_state_dict(keep, strict=False)
                train_info["warm_start"] = init_path.name
                train_info["warm_start_loaded_tensors"] = len(keep)
                print(f"warm start Stage A from {init_path.name}: "
                      f"{len(keep)} tensors; fresh init: "
                      f"{sorted({k.split('.')[0] for k in res.missing_keys} - set(stage_a))}",
                      flush=True)
            t0 = time.time()
            fp32_last = train_fp32(model, aug, ns.fp32_steps, ns.lr_fp32,
                                   reject_pool=reject_pool,
                                   real_pool=real_pool, v135=v135,
                                   real_frame_pool=real_frame_pool)
            torch.save(model.state_dict(), FP32_STATE)
            print(f"FP32 training done in {time.time()-t0:.1f}s", flush=True)

            model.eval()
            calib_x, calib_frames = build_calibration_tensor(
                ds, aug, 1024, v135=v135, n_frames=32)
            model.freeze_quantization(calib_x, calib_frames, verbose=True)
            train_info["fp32_steps"] = ns.fp32_steps
            train_info["fp32_last_losses"] = fp32_last
            train_info["qat_exponents"] = model.export_int8()["activation_exponents"]
            t0 = time.time()
            qat_last = train_qat(model, aug, ns.qat_steps, ns.lr_qat,
                                 reject_pool=reject_pool,
                                 real_pool=real_pool, v135=v135,
                                 real_frame_pool=real_frame_pool)
            torch.save(model.state_dict(), QAT_STATE)
            train_info["qat_steps"] = ns.qat_steps
            train_info["qat_last_losses"] = qat_last
            print(f"QAT training done in {time.time()-t0:.1f}s", flush=True)

        exp = model.export_int8()
        np.save(HERE / "z8_npd_export.npy", exp, allow_pickle=True)
        sizes = write_weights_header(exp, WEIGHTS_HEADER)
        np.savez_compressed(WEIGHTS_NPZ, exp=np.array(exp, dtype=object))
        train_info["weight_sizes"] = sizes
        print("weights header written:", sizes["total_weight_bytes"], "int8 weights,",
              sizes["total_param_bytes"], "total param bytes", flush=True)

    macs = Z8NPDNet16.mac_count()
    # parity vectors from held-out test frames
    parity_frames = select_parity_frames(ds)
    write_parity_vectors(PARITY_BIN, parity_frames, exp)
    print("parity vectors written:", PARITY_BIN.name,
          f"({len(parity_frames)} held-out frames)", flush=True)

    manifest = {
        "model": "Z8-NPDNet-v4",
        "description": "Z 8-native 16-window (4x4) INT8 Neural PDAF: shared per-window 1D CNN + 4x4 cross-window integer self-attention + non-linear joint 1D CNN cost-volume refinement + integer local quadratic centroid readout",
        "created_by": "train_and_eval.py",
        "torch_version": torch.__version__,
        "device": str(DEVICE),
        "dataset": {
            "captures": [
                "captures/z2470f28_gen1 (24 files, 192 frames, 3072 windows)",
                "captures/z2470f28_gen1_batch2 (24 files, 192 frames, 3072 windows)",
            ],
            "total_files": 48, "total_frames": 384, "total_windows": 6144,
            "zero_leakage_split": {
                "train_aug_pool": {
                    "files": 35, "frames": 280, "windows": 4480,
                    "gen1": "Z8NPD00..17.BIN (18 files)",
                    "batch2": "Z8NPD00..15.BIN + Z8NPD17.BIN (17 files)",
                    "clean_windows": len(aug.clean),
                    "filtered_pseudo_windows": len(aug.pseudo),
                },
                "held_out_test": {
                    "files": 12, "frames": 96, "windows": 1536,
                    "gen1": "Z8NPD18..23.BIN (6 files, positive regime)",
                    "batch2": "Z8NPD18..23.BIN (6 files, negative/zero/positive regime)",
                },
                "unseen_redbox_diagnostic": {
                    "file": "batch2/Z8NPD16.BIN (8 frames, 128 windows, all D==3, excluded from training)",
                },
            },
        },
        "input": {
            "channels": ["ch0=L_norm[65] q7", "ch1=R_rev_norm[65] q7",
                         "ch2=L_mask[65] (127 where nonzero)", "ch3=R_rev_mask[65]"],
            "q7_to_u8_integer_formula": "u8 = (q7*255 + 63) // 127",
            "normalization_integer_formula": "q7 = ((v - min_nz)*127 + rng//2) // rng inside nonzero support, else 0",
        },
        "architecture": {
            "stage_a": [
                "Conv1d(4->6,k=7,pad=3,dil=1,ReLU)",
                "Conv1d(6->6,k=7,pad=6,dil=2,ReLU)",
                "Conv1d(6->4,k=5,pad=8,dil=4,ReLU)",
                "score Conv1d(4->1,k=1,ReLU) -> score_single[65]",
                "quality mean-pool(feat[4]) -> Linear(4->1,ReLU) -> quality_u8",
            ],
            "stage_b": [
                "B1 G0[65] = Q16-normalized quality-weighted consensus of 16 windows",
                "B2 agr[w] = integer squared-cosine of (S[w]-64, G0-64) in 0..255 (no sqrt/expf)",
                "B3 aw[w]=(Q*agr+128)>>8; G_att[65] attention global consensus; S3_att[w][65] 3x3 attention consensus",
                "B4 J[w]=[S[w],G_att,S3_att[w],agr[w]] -> fuse1 QLayer(4->6,k5,p2) -> fuse2 QLayer(6->1,k3,p1) -> score_fused",
                "B5 valid QLayer(5->1,linear) over [Q, 3x3 mean Q, |peak_single-peak_fused|*4, global mean Q, agr]",
            ],
            "readout": "argmax clamped 1..63; 5-tap clamped local window; nonnegative quadratic weights (s - min5)^2; fixed-point centroid in Q8; disp_q8 = 2*i_soft_q8 - 16384",
            "target_peak": f"i_mid = 32 + 0.5 * disp_px (trained Gaussian sigma={SIGMA_TARGET}, baseline 0.25, peak 0.90)",
            "activation_exponents": exp.get("activation_exponents"),
            "att_base": exp.get("att_base"),
        },
        "quantization": {
            "weights": "per-output-channel symmetric INT8 [-127,127], power-of-two scale 2^-ws",
            "activations": "uint8 [0,255] grid with per-layer power-of-two range 2^e (pure ReLU/clamp)",
            "requantization": "acc = sum(q_in * w_int) + bias_int; q_out = clamp(floor((acc + 2^(shift-1))/2^shift), 0, 255); shift = ws + e_out - e_in",
            "readout": "integer-only quadratic centroid (no float, no expf)",
            "qat": "straight-through estimator, exact integer-grid QAT forward",
            "layers": {
                name: {
                    "weight_shape": list(ld["weight"].shape),
                    "weight_shift_ws": [int(x) for x in ld["weight_shift"].tolist()],
                    "requant_shift_eff": [int(x) for x in ld["shift"].tolist()],
                    "in_exp": int(ld["in_exp"]), "out_exp": int(ld["out_exp"]),
                    "weight_bytes": int(ld["weight"].size),
                    "bias_bytes": int(ld["bias"].size * 4),
                } for name, ld in exp["layers"].items()
            },
        },
        "compute_and_size": {
            **macs,
            "int8_weight_bytes": int(sum(ld["weight"].size for ld in exp["layers"].values())),
            "int32_bias_bytes": int(sum(ld["bias"].size * 4 for ld in exp["layers"].values())),
            "total_param_bytes": (
                int(sum(ld["weight"].size for ld in exp["layers"].values()))
                + int(sum(ld["bias"].size * 4 for ld in exp["layers"].values()))
                + int(sum(ld["shift"].size for ld in exp["layers"].values()))),
            "budget_checks": {
                "stage_a_per_window_le_40000": macs["stage_a_per_window"] <= 40000,
                "total_16windows_le_800000": macs["total_16windows"] <= 800000,
                "int8_weights_le_12KB": int(sum(ld["weight"].size for ld in exp["layers"].values())) <= 12288,
            },
        },
        "parity_vectors": {
            "file": "parity_vectors.bin",
            "format": "magic Z8NPDPV1; 16 held-out real Z 8 4x4 frames (16 windows each); raw L/R i32; canonical q7 u8; Python exact-integer reference outputs (score_single, quality, score_fused, valid, disp_single_q8, disp_fused_q8)",
            "frames": [
                {"source": fr.source, "file_idx": fr.file_idx, "frame_idx": fr.frame_idx}
                for fr in parity_frames
            ],
        },
        "training": train_info,
        "files": {
            "weights_header": "z8_npd_weights_int8.h",
            "eval_report": "eval_report.json",
            "parity_vectors": "parity_vectors.bin",
            "inference_api": "z8_npd_infer.h",
            "scalar_kernel": "z8_npd_infer_scalar.c",
            "neon_kernel": "z8_npd_infer_neon.c",
            "parity_test": "test_npd_parity.c",
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("manifest written:", MANIFEST_JSON.name, flush=True)

    if ns.skip_eval:
        return 0

    print("evaluating suites 1 & 2 (held-out real frames)...", flush=True)
    suite1, suite2, frame_cache = evaluate_heldout_suites(ds, exp)
    focus_bins = focus_lock_diagnostics(frame_cache)
    print("evaluating suite 3 (branch occlusion stress)...", flush=True)
    suite3 = evaluate_suite3(ds, exp)
    print("evaluating suite 4 (noise stress)...", flush=True)
    suite4 = evaluate_suite4(ds, exp)
    print("evaluating suite 5 (shift symmetry)...", flush=True)
    suite5 = evaluate_suite5(ds, exp)
    print("evaluating unseen red-box diagnostic...", flush=True)
    redbox = evaluate_redbox(ds, exp)

    print("evaluating suite 6 (Viltrox 135/1.8 held-out encoder truth)...", flush=True)
    suite6 = V135.evaluate_heldout(exp, D, infer_frame_int8)
    by_batch = suite6["by_batch"]
    expected6 = ["v2_mid", "v2_close", "n24_24mm", "n2470_70_f4", "n600_all",
                 "n50_f18", "n50_f28", "n50_f4_f56", "n24120_f4", "n24120_f56",
                 "combined"]
    for name in expected6:
        if name not in by_batch:
            print(f"Suite6[{name}] (not reported by V135.evaluate_heldout)", flush=True)
    ordered6 = ([n for n in expected6 if n in by_batch]
                + [n for n in by_batch if n not in expected6])
    for batch_name in ordered6:
        bins = by_batch[batch_name]
        for key, b in bins.items():
            if b.get("n"):
                d3 = b["D3_MAE"]
                d3s = f"{d3:.2f}" if d3 is not None else "None"
                print(f"Suite6[{batch_name}] |gt| {key:10s} n={b['n']:4d} "
                      f"hc%={b['hc_pct']:5.1f} MAE={b['MAE']:.2f} "
                      f"med={b['median_AE']:.2f} sgn={b['sign_acc']:.3f} "
                      f"D3_MAE={d3s} q_med={b['q_med']:.0f} "
                      f"v_med={b['v_med']:.0f}", flush=True)
            else:
                print(f"Suite6[{batch_name}] |gt| {key:10s} n=0", flush=True)

    report = {
        "model": "Z8-NPDNet-v4",
        "created_by": "train_and_eval.py",
        "elapsed_eval_plus_train_sec": float(time.time() - t_start),
        "dataset_split": manifest["dataset"]["zero_leakage_split"],
        "compute_and_size": manifest["compute_and_size"],
        "suite1_heldout_real_z8_clean": suite1,
        "suite1_focus_lock_bins": focus_bins,
        "suite2_heldout_real_z8_nikon_rejected_rescue": suite2,
        "suite3_real_curve_4x4_branch_occlusion_stress": suite3,
        "suite4_low_light_high_noise_stress": suite4,
        "suite5_shifted_real_curve_symmetry_minus32_plus32": suite5,
        "redbox_diagnostic_unseen_batch2_Z8NPD16": redbox,
        "suite6_viltrox135_heldout_encoder_truth": suite6,
        "notes": {
            "nikon_stock_suite1": "On held-out clean windows the Nikon disparity_q8 is the ground-truth reference, so stock error is 0 by definition; its key cost is rejecting 1960/3072 or 763/1536 windows depending on split.",
            "classical_baseline": "Classical 1-valley argmin on min-max normalized L + R_rev combined cost with non-zero masking and parabolic subpixel refinement; fails on separated valleys where the neural midpoint readout succeeds.",
            "synthetic_suites": "Suites 3, 4, 5 use real held-out Z 8 curves modified synthetically (blends/noise/shifts); Nikon stock has no synthetic-run output and is marked unavailable.",
            "redbox_metric_definition": "Recovered window = valid_u8 >= 128 AND quality_u8 >= 128 AND |disp_fused - frame_median| <= 2.0 px; frame recovered if >= 12/16 (and >=8/16 reported) windows recovered.",
        },
    }
    EVAL_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("eval report written:", EVAL_JSON.name, flush=True)
    # compact console summary
    print("\n=== SUMMARY ===")
    for split in ["gen1", "batch2", "combined"]:
        s1 = suite1[split]["methods"]
        print(f"Suite1 {split}: clean n={suite1[split]['n_clean']} "
              f"classical MAE {s1['classical_1valley_argmin']['mae_px']:.4f} | "
              f"single MAE {s1['z8npdnet16_single_int8']['mae_px']:.4f} | "
              f"fused MAE {s1['z8npdnet16_fused_int8']['mae_px']:.4f}")
        s2 = suite2[split]["methods"]
        print(f"Suite2 {split}: rejected n={suite2[split]['n_rejected']} "
              f"fused cov {s2['z8npdnet16_fused_int8']['coverage']} "
              f"agree {s2['z8npdnet16_fused_int8']['agreement_rate_lt2px']}")
    for method, d in focus_bins["combined"].items():
        print(f"Focus-lock combined {method}:")
        for name, v in d.items():
            if isinstance(v, dict):
                if v["n"]:
                    print(f"  |gt| {name:8s} n={v['n']:4d} "
                          f"MAE {v['mae_px']:.4f} bias {v['bias_px']:+.4f}")
            elif v is not None:
                print(f"  {name} {v:+.4f}")
    for split in ["gen1", "batch2", "combined"]:
        s3 = suite3[split]["methods"]
        print(f"Suite3 {split}: occ n={suite3[split]['n_occluded']} "
              f"classical MAE {s3['classical_1valley_argmin']['mae_occluded_px']:.3f} | "
              f"single {s3['z8npdnet16_single_int8']['mae_occluded_px']:.3f} | "
              f"fused {s3['z8npdnet16_fused_int8']['mae_occluded_px']:.3f} "
              f"fused recovery {s3['z8npdnet16_fused_int8']['subject_recovery_rate_lt2px']:.3f}")
    print("Suite5 combined symmetry bin bias:",
          {k: (round(v["bias_px"], 4) if v.get("bias_px") is not None else None)
           for k, v in suite5["combined"]["methods"]["z8npdnet16_fused_int8"].items()
           if isinstance(v, dict) and "bias_px" in v})
    print("Red-box diag: windows high-conf", redbox["windows_high_conf"],
          "recovered", redbox["windows_recovered_high_conf_and_consistent"],
          "frames >=12/16", redbox["frames_recovered_ge12_of16"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
