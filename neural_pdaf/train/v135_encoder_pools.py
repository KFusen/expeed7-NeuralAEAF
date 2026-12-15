#!/usr/bin/env python3
"""Viltrox AF 135mm f/1.8 LAB Z encoder-truth pools for Z8-NPDNet-v3.

Sources
  v135_b2   : captures/viltrox_135f18_lab_z_batch2  (17 files; 00..12 train, 13..16 held-out)
  v135_v2   : datasets/viltrox135_cap_v2            (66 files; HELD_OUT_V2 held-out, 56 train)
  v135_v2b2 : datasets/viltrox135_cap_v2_batch2     (66 files; HELD_OUT_V2B2 held-out, 57 train)

Encoder physical truth
  v2   : gt_disp_px = (POS_LOCK - lens_pos) / SLOPE
  v2b2 : piecewise per file range, see gt_from_lens_pos_b2()

Zero leakage: every training pool is built from train files only; the blind
evaluation uses only held-out files (asserted at load time).
"""
from __future__ import annotations

import pathlib
import re
import sys
from typing import Optional

import numpy as np

ROOT = pathlib.Path(
    r"C:\Users\chyfa\.gemini\antigravity\scratch\z8-311-expeed7-models\selftrain")
PARSE_DIR = ROOT / "rel_0522_npd_cap_v2"
B2_DIR = ROOT / "neural_pdaf" / "captures" / "viltrox_135f18_lab_z_batch2"
V2_DIR = ROOT / "datasets" / "viltrox135_cap_v2"
V2B2_DIR = ROOT / "datasets" / "viltrox135_cap_v2_batch2"

if str(PARSE_DIR) not in sys.path:
    sys.path.insert(0, str(PARSE_DIR))
import parse_z8npd as P  # noqa: E402

POS_LOCK = 5154.8
SLOPE = 34.46
HELD_OUT_V2 = frozenset({9, 10, 34, 37, 39, 45, 46, 55, 64, 65})
TRAIN_V2 = tuple(i for i in range(66) if i not in HELD_OUT_V2)
HELD_OUT_V2B2 = frozenset({10, 25, 27, 32, 44, 51, 52, 58, 60})
TRAIN_V2B2 = tuple(i for i in range(66) if i not in HELD_OUT_V2B2)
B2_TRAIN = tuple(range(0, 13))
B2_TEST = tuple(range(13, 17))
Q8_LIMIT = 0x3E000

# NIKKOR Z 24-70mm f/2.8 S @ 24mm (NPD1 v2 encoder truth)
N24_DIR = ROOT / "datasets" / "nikkor2470_24mm_cap_v2"
POS_LOCK_N24 = 3378.4
SLOPE_N24 = 303.66
HELD_OUT_N24 = frozenset({5, 12, 18, 25, 31, 36})

assert not (set(TRAIN_V2) & HELD_OUT_V2)
assert not (set(TRAIN_V2B2) & HELD_OUT_V2B2)
assert len(TRAIN_V2B2) == 57 and len(HELD_OUT_V2B2) == 9
assert not (set(B2_TRAIN) & set(B2_TEST))

EVAL_BINS = [(0.0, 4.0), (4.0, 12.0), (12.0, 25.0), (25.0, 40.0),
             (40.0, 58.0), (80.0, 999.0)]

# file-path registry for the explicit zero-leakage assertions
_SEEN = {"train": set(), "heldout": set()}


def gt_from_lens_pos(lens_pos: float) -> float:
    return (POS_LOCK - float(lens_pos)) / SLOPE


def gt_from_lens_pos_b2(file_idx: int, lens_pos: float) -> Optional[float]:
    """Piecewise encoder truth for viltrox135_cap_v2_batch2 (None = no truth)."""
    lp = float(lens_pos)
    if 9 <= file_idx <= 19:
        return (15421.8 - lp) / 42.08
    if 24 <= file_idx <= 36:
        return (14419.8 - lp) / 44.82
    if 48 <= file_idx <= 65:
        return (14554.8 - lp) / 54.31
    if 37 <= file_idx <= 47:  # far-end sweep, pure bokeh (>= 80 px)
        return (14480.0 - lp) / 45.0
    return None


def _no_gt(file_idx: int, lens_pos: float):
    return None


def _v2_gt(file_idx: int, lens_pos: float):
    return gt_from_lens_pos(lens_pos)


def _file_index(path: pathlib.Path) -> int:
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1))


def _n24_gt(file_idx: int, lens_pos: float):
    return (POS_LOCK_N24 - float(lens_pos)) / SLOPE_N24


def _n24_all_idx() -> list:
    return sorted(_file_index(p) for p in N24_DIR.glob("Z8NPD*.BIN"))


def _n24_train_idx() -> tuple:
    train = tuple(i for i in _n24_all_idx() if i not in HELD_OUT_N24)
    assert not (set(train) & HELD_OUT_N24)
    return train


def load_frames(directory: pathlib.Path, source: str, idx_set,
                gt_fn=_v2_gt, role: str = "train") -> list:
    """Decode files whose numeric index is in idx_set (strictly filtered).

    role: "train" or "heldout"; train/heldout file paths must never intersect
    and a held-out load must return > 0 frames.
    """
    assert role in _SEEN
    idx_set = set(idx_set)
    frames = []
    paths = []
    for path in sorted(directory.glob("Z8NPD*.BIN")):
        fi = _file_index(path)
        if fi not in idx_set:
            continue
        paths.append(str(path.resolve()))
        rep = P.decode_file(path.read_bytes())
        for fr_i, fr in enumerate(rep["frames"]):
            hdr = fr["header"]
            wins = []
            for wd in fr["windows"]:
                if wd is None:
                    wins.append(dict(L=np.zeros(65, np.int32),
                                     R=np.zeros(65, np.int32),
                                     state_D=3, disparity_q8=P.INVALID_DISPARITY,
                                     empty=True))
                    continue
                L = np.asarray(wd["L"], dtype=np.int32)
                R = np.asarray(wd["R"], dtype=np.int32)
                empty = not (L.max() > L.min() and R.max() > R.min())
                wins.append(dict(L=L, R=R, state_D=int(wd["state_D"]),
                                 disparity_q8=int(wd["disparity_q8"]),
                                 empty=bool(empty)))
            gt = gt_fn(fi, hdr["lens_pos"])
            frames.append(dict(source=source, file_idx=fi, frame_idx=fr_i,
                               lens_pos=int(hdr["lens_pos"]),
                               gt_disp=None if gt is None else float(gt),
                               windows=wins))
    other = "heldout" if role == "train" else "train"
    _SEEN[role].update(paths)
    assert not (_SEEN["train"] & _SEEN["heldout"]), \
        "train / held-out file path leakage"
    assert not (set(paths) & _SEEN[other]), "train / held-out file path leakage"
    if role == "heldout":
        assert len(frames) > 0, f"held-out set empty for {directory} {sorted(idx_set)}"
    return frames


def _valid_label(w) -> bool:
    return w["state_D"] < 3 and abs(w["disparity_q8"]) < Q8_LIMIT


def _frame_feats(frames_wins, D, mirror: bool) -> np.ndarray:
    out = np.empty((16, 4, 65), dtype=np.uint8)
    for i, w in enumerate(frames_wins):
        L, R = w["L"], w["R"]
        if mirror:
            L, R = L[::-1].copy(), R[::-1].copy()
        out[i] = D.normalize_window_features(L, R)
    return out


def load_train_frames() -> list:
    """All training frames: old b2 (no truth), v2 and v2b2 (encoder truth)."""
    return (load_frames(B2_DIR, "v135_b2", B2_TRAIN, _no_gt, "train")
            + load_frames(V2_DIR, "v135_v2", TRAIN_V2, _v2_gt, "train")
            + load_frames(V2B2_DIR, "v135_v2b2", TRAIN_V2B2,
                          gt_from_lens_pos_b2, "train")
            + load_frames(N24_DIR, "n24_24mm", _n24_train_idx(), _n24_gt,
                          "train"))


def build_clean_pool(D, frames=None):
    """v135_clean_pool: (feats[N,4,65], mirrored feats, disp[N]) from train files."""
    if frames is None:
        frames = load_train_frames()
    feats, mirr, disp = [], [], []
    for fr in frames:
        for w in fr["windows"]:
            if w["empty"] or not _valid_label(w):
                continue
            d = w["disparity_q8"] / 256.0
            if abs(d) > 50.0:
                continue
            feats.append(D.normalize_window_features(w["L"], w["R"]))
            mirr.append(D.normalize_window_features(w["L"][::-1].copy(),
                                                    w["R"][::-1].copy()))
            disp.append(d)
    return (np.stack(feats).astype(np.uint8), np.stack(mirr).astype(np.uint8),
            np.array(disp, dtype=np.float32))


def build_clean_frame_pool(D, frames=None, min_valid: int = 6):
    """Real clean 16-window frames (n_valid >= min_valid), original + mirrored."""
    if frames is None:
        frames = load_train_frames()
    F_, DISP, MASK = [], [], []
    for fr in frames:
        ok = [(not w["empty"]) and _valid_label(w)
              and abs(w["disparity_q8"] / 256.0) <= 50.0 for w in fr["windows"]]
        if sum(ok) < min_valid:
            continue
        d0 = np.array([w["disparity_q8"] / 256.0 if o else 0.0
                       for w, o in zip(fr["windows"], ok)], np.float32)
        m0 = np.array(ok, np.float32)
        for sign, mirror in ((1.0, False), (-1.0, True)):
            F_.append(_frame_feats(fr["windows"], D, mirror))
            DISP.append(sign * d0)
            MASK.append(m0)
    if not F_:
        return dict(feats=np.zeros((0, 16, 4, 65), np.uint8),
                    disp=np.zeros((0, 16), np.float32),
                    mask=np.zeros((0, 16), np.float32))
    return dict(feats=np.stack(F_).astype(np.uint8), disp=np.stack(DISP),
                mask=np.stack(MASK))


def _tier(ag: float) -> float:
    if ag <= 26.0:
        return 0.92
    if ag <= 42.0:
        return 0.82
    return 0.68


def build_enc_d3_frame_pool(D, frames):
    """v135_enc_d3_frame_pool: encoder-truth supervised 16-window frames."""
    F_, DISP, MASK, Q, V, W = [], [], [], [], [], []
    for fr in frames:
        gt = fr["gt_disp"]
        if gt is None or abs(gt) > 50.0:
            continue
        if sum(0 if w["empty"] else 1 for w in fr["windows"]) < 4:
            continue
        for sign, mirror in ((1.0, False), (-1.0, True)):
            disp = np.zeros(16, np.float32)
            mask = np.zeros(16, np.float32)
            q = np.full(16, 0.04, np.float32)
            v = np.full(16, 0.04, np.float32)
            for i, w in enumerate(fr["windows"]):
                if w["empty"]:
                    continue
                mask[i] = 1.0
                if _valid_label(w):
                    disp[i] = sign * (w["disparity_q8"] / 256.0)
                else:
                    disp[i] = sign * gt
                t = _tier(abs(float(disp[i])))
                q[i] = t
                v[i] = t
            F_.append(_frame_feats(fr["windows"], D, mirror))
            DISP.append(disp)
            MASK.append(mask)
            Q.append(q)
            V.append(v)
            W.append(2.0 if abs(gt) > 10.0 else 1.0)
    w = np.array(W, dtype=np.float64)
    return dict(feats=np.stack(F_).astype(np.uint8), disp=np.stack(DISP),
                mask=np.stack(MASK), q=np.stack(Q), v=np.stack(V),
                prob=w / w.sum())


def build_bokeh_neg_frame_pool(D, frames):
    """v135_bokeh_neg_frame_pool: |gt| >= 75 px pure f/1.8 bokeh frames."""
    F_ = []
    for fr in frames:
        if fr["gt_disp"] is None or abs(fr["gt_disp"]) < 75.0:
            continue
        for mirror in (False, True):
            F_.append(_frame_feats(fr["windows"], D, mirror))
    if not F_:
        return dict(feats=np.zeros((0, 16, 4, 65), np.uint8))
    return dict(feats=np.stack(F_).astype(np.uint8))


def build_all_pools(D) -> dict:
    frames = load_train_frames()
    return dict(
        clean=build_clean_pool(D, frames),
        enc=build_enc_d3_frame_pool(D, frames),
        bokeh=build_bokeh_neg_frame_pool(D, frames),
        clean_frames=build_clean_frame_pool(D, frames),
    )


# ---------------------------------------------------------------------------
# Zero-leakage blind evaluation
# ---------------------------------------------------------------------------
_BATCH_OF_SOURCE = {"v135_v2": "v2_mid", "v135_v2b2": "v2_close",
                    "v135_b2": "b2_old", "n24_24mm": "n24_24mm"}


def _bin_report(recs) -> dict:
    bins = {}
    for lo, hi in EVAL_BINS:
        sel = [r for r in recs if lo <= r[0] < hi]
        d3 = [r for r in sel if r[6]]
        key = f"[{lo:g},{hi:g})"
        if not sel:
            bins[key] = dict(n=0)
            continue
        err = np.array([r[1] for r in sel])
        bins[key] = dict(
            n=len(sel),
            hc_pct=100.0 * float(np.mean([r[3] for r in sel])),
            MAE=float(err.mean()),
            median_AE=float(np.median(err)),
            sign_acc=float(np.mean([r[2] for r in sel])),
            n_D3=len(d3),
            D3_MAE=float(np.mean([r[1] for r in d3])) if d3 else None,
            D3_sign_acc=float(np.mean([r[2] for r in d3])) if d3 else None,
            q_med=float(np.median([r[4] for r in sel])),
            v_med=float(np.median([r[5] for r in sel])),
        )
    return bins


def evaluate_heldout(exp: dict, D, infer_frame_int8) -> dict:
    """Blind test: HELD_OUT_V2 (mid) + HELD_OUT_V2B2 (close), both encoder truth,
    plus v135_b2 13..16 (Nikon clean median reference).  Per |gt| bin metrics for
    v2_mid, v2_close and combined."""
    f_mid = load_frames(V2_DIR, "v135_v2", HELD_OUT_V2, _v2_gt, "heldout")
    f_close = load_frames(V2B2_DIR, "v135_v2b2", HELD_OUT_V2B2,
                          gt_from_lens_pos_b2, "heldout")
    f_old = load_frames(B2_DIR, "v135_b2", B2_TEST, _no_gt, "heldout")
    f_n24 = load_frames(N24_DIR, "n24_24mm", HELD_OUT_N24, _n24_gt, "heldout")
    assert len(f_mid) > 0 and len(f_close) > 0 and len(f_old) > 0
    assert len(f_n24) > 0, "n24_24mm held-out set empty"
    assert not (_SEEN["train"] & _SEEN["heldout"]), "train / held-out leakage"
    frames = f_mid + f_close + f_old + f_n24
    assert len(frames) > 0
    recs = []  # (|gt|, err, sign_ok, hc, q, v, is_D3, batch)
    for fr in frames:
        if fr["source"] == "v135_b2":
            cl = [w["disparity_q8"] / 256.0 for w in fr["windows"]
                  if _valid_label(w)]
            if not cl:
                continue
            gt = float(np.median(cl))
        else:
            gt = fr["gt_disp"]
            if gt is None:
                continue
        batch = _BATCH_OF_SOURCE[fr["source"]]
        feats = _frame_feats(fr["windows"], D, False)
        out = infer_frame_int8(feats, exp)
        for i, w in enumerate(fr["windows"]):
            if w["empty"]:
                continue
            pred = float(out["disp_fused_q8"][i]) / 256.0
            q = int(out["quality"][i])
            v = int(out["valid"][i])
            wgt = gt
            if batch == "n24_24mm" and _valid_label(w):
                wgt = w["disparity_q8"] / 256.0
            sok = (np.sign(pred) == np.sign(wgt)) if abs(wgt) > 1e-9 else abs(pred) < 0.5
            rec = (abs(wgt), abs(pred - wgt), bool(sok),
                   bool(q >= 128 and v >= 128), q, v, w["state_D"] >= 3,
                   batch)
            recs.append(rec)
    assert len(recs) > 0, "blind set produced no windows"
    by_batch = {
        "v2_mid": _bin_report([r for r in recs if r[7] == "v2_mid"]),
        "v2_close": _bin_report([r for r in recs if r[7] == "v2_close"]),
        "n24_24mm": _bin_report([r for r in recs if r[7] == "n24_24mm"]),
        "combined": _bin_report(recs),
    }
    return dict(
        held_out_n24_files=sorted(HELD_OUT_N24),
        held_out_v2_files=sorted(HELD_OUT_V2),
        held_out_v2b2_files=sorted(HELD_OUT_V2B2),
        held_out_b2_files=list(B2_TEST),
        n_frames=len(frames),
        n_windows=len(recs),
        bins=by_batch["combined"],
        by_batch=by_batch,
    )
