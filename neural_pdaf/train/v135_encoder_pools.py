#!/usr/bin/env python3
"""Multi-lens real-silicon encoder-truth pools for Z8-NPDNet-v4.

Sources (22 datasets, 5 lens families)
  family "v135"  : v135_b2 (captures, 00..12 train / 13..16 test, no truth),
                   v2_mid (viltrox135_cap_v2), v2_close (viltrox135_cap_v2_batch2)
  family "n2470" : n24_24mm, n2470_70_f4
  family "n600"  : n600_f63_b1, n600_f63_b2, n600_f80, n600_f11
  family "n50"   : n50_f18, n50_f28, n50_f40, n50_f56, n50_f80
  family "n24120": n24120_{24,50,70,120}mm_{f4,f56}

Encoder physical truth
  linear (NPD1 v2) : gt_disp_px = (POS_LOCK - lens_pos) / SLOPE
  v2_close         : piecewise per file range, see gt_from_lens_pos_b2()

Zero leakage: every training pool is built from train files only; the blind
evaluation uses only held-out files (asserted at load time).

Family-balanced sampling: every pool exposes per-item ``probs`` (float64, sum 1)
giving each lens family present in the pool equal total weight.
"""
from __future__ import annotations

import os
import pathlib
import re
import struct
import sys
from typing import Optional

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ROOT = pathlib.Path(os.environ.get("Z8_NPD_ROOT", str(REPO_ROOT)))
PARSE_DIR = REPO_ROOT / "tools"
B2_DIR = ROOT / "neural_pdaf" / "captures" / "viltrox_135f18_lab_z_batch2"
V2_DIR = ROOT / "datasets" / "viltrox135_cap_v2"
V2B2_DIR = ROOT / "datasets" / "viltrox135_cap_v2_batch2"

if str(PARSE_DIR) not in sys.path:
    sys.path.insert(0, str(PARSE_DIR))
import parse_z8npd as P  # noqa: E402,F401  (INVALID_DISPARITY and format constants)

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

# (name, eval_group, family, subdir, pos_lock, slope, min_idx, held_out, skip_zero_pos)
EXTRA_V2_SPECS = [
    ("n2470_70_f4",  "n2470_70_f4", "n2470",  "nikkor2470_70mm_f4_cap_v2",    1476.4,   91.95, 0,  frozenset({6, 13, 20, 27, 34, 41, 45}), False),
    ("n600_f63_b1",  "n600_all",    "n600",   "nikkor600_f63_cap_v2",        11722.4,   49.45, 0,  frozenset({5, 11, 17, 23, 29, 33}), False),
    ("n600_f63_b2",  "n600_all",    "n600",   "nikkor600_f63_batch2_cap_v2", 11832.8,   48.20, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n600_f80",     "n600_all",    "n600",   "nikkor600_f80_cap_v2",        11818.1,   46.45, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n600_f11",     "n600_all",    "n600",   "nikkor600_f11_cap_v2",        11673.7,   39.72, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n50_f18",      "n50_f18",     "n50",    "nikkor50_f18_cap_v2",           295.6,   10.97, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n50_f28",      "n50_f28",     "n50",    "nikkor50_f28_cap_v2",           309.9,   17.50, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n50_f40",      "n50_f4_f56",  "n50",    "nikkor50_f40_cap_v2",           307.3,   25.49, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n50_f56",      "n50_f4_f56",  "n50",    "nikkor50_f56_cap_v2",           309.5,   46.45, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n50_f80",      "n50_f4_f56",  "n50",    "nikkor50_f80_cap_v2",           309.5,   46.45, 2,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), True),
    ("n24120_24_f4", "n24120_f4",   "n24120", "nikkor24120_24mm_f4_cap_v2",   8458.9, 2351.83, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_24_f56", "n24120_f56", "n24120", "nikkor24120_24mm_f56_cap_v2",  7532.4, 4158.07, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_50_f4", "n24120_f4",   "n24120", "nikkor24120_50mm_f4_cap_v2",   8375.7,  725.96, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_50_f56", "n24120_f56", "n24120", "nikkor24120_50mm_f56_cap_v2",  8995.0,  827.28, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_70_f4", "n24120_f4",   "n24120", "nikkor24120_70mm_f4_cap_v2",   8961.2,  394.32, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_70_f56", "n24120_f56", "n24120", "nikkor24120_70mm_f56_cap_v2",  8919.9,  623.69, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_120_f4", "n24120_f4",  "n24120", "nikkor24120_120mm_f4_cap_v2",  7316.0,  128.44, 0,  frozenset({10, 22, 34, 46, 58, 70, 82, 92}), False),
    ("n24120_120_f56", "n24120_f56", "n24120", "nikkor24120_120mm_f56_cap_v2", 8674.8, 206.40, 10, frozenset({14, 26, 38, 50, 62, 74, 86, 92}), False),
]
assert len(EXTRA_V2_SPECS) == 18

assert not (set(TRAIN_V2) & HELD_OUT_V2)
assert not (set(TRAIN_V2B2) & HELD_OUT_V2B2)
assert len(TRAIN_V2B2) == 57 and len(HELD_OUT_V2B2) == 9
assert not (set(B2_TRAIN) & set(B2_TEST))

EVAL_BINS = [(0.0, 4.0), (4.0, 12.0), (12.0, 25.0), (25.0, 40.0),
             (40.0, 58.0), (80.0, 999.0)]

# file-path registry for the explicit zero-leakage assertions
_SEEN = {"train": set(), "heldout": set()}


# ---------------------------------------------------------------------------
# Ground-truth functions
# ---------------------------------------------------------------------------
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


def _linear_gt(pos_lock: float, slope: float):
    def fn(file_idx: int, lens_pos: float):
        return (pos_lock - float(lens_pos)) / slope
    return fn


def _file_index(path: pathlib.Path) -> int:
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1))


def _all_idx(directory: pathlib.Path) -> list:
    return sorted(_file_index(p) for p in directory.glob("Z8NPD*.BIN"))


# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------
def _make_sources() -> list:
    """List of source dicts: name, group, family, dir, train(), held, gt_fn,
    skip_zero, native_gt (True -> use window-level Nikon disparity as eval truth
    when valid)."""
    src = [
        dict(name="v135_b2", group="b2_old", family="v135", dir=B2_DIR,
             train=lambda: B2_TRAIN, held=B2_TEST, gt_fn=_no_gt,
             skip_zero=False, native_gt=False),
        dict(name="v2_mid", group="v2_mid", family="v135", dir=V2_DIR,
             train=lambda: TRAIN_V2, held=HELD_OUT_V2, gt_fn=_v2_gt,
             skip_zero=False, native_gt=False),
        dict(name="v2_close", group="v2_close", family="v135", dir=V2B2_DIR,
             train=lambda: TRAIN_V2B2, held=HELD_OUT_V2B2,
             gt_fn=gt_from_lens_pos_b2, skip_zero=False, native_gt=False),
    ]

    def mk_train(directory, held, min_idx):
        def fn():
            tr = tuple(i for i in _all_idx(directory)
                       if i >= min_idx and i not in held)
            assert not (set(tr) & set(held))
            return tr
        return fn

    src.append(dict(name="n24_24mm", group="n24_24mm", family="n2470",
                    dir=N24_DIR, train=mk_train(N24_DIR, HELD_OUT_N24, 0),
                    held=HELD_OUT_N24, gt_fn=_linear_gt(POS_LOCK_N24, SLOPE_N24),
                    skip_zero=False, native_gt=True))
    for (name, group, family, sub, pl, sl, min_idx, held, skip0) in EXTRA_V2_SPECS:
        d = ROOT / "datasets" / sub
        held_eff = frozenset(i for i in held if i >= min_idx)
        src.append(dict(name=name, group=group, family=family, dir=d,
                        train=mk_train(d, held_eff, min_idx), held=held_eff,
                        gt_fn=_linear_gt(pl, sl), skip_zero=skip0,
                        native_gt=True))
    return src


SOURCES = _make_sources()
_FAMILY_OF_SOURCE = {s["name"]: s["family"] for s in SOURCES}
_BATCH_OF_SOURCE = {s["name"]: s["group"] for s in SOURCES}
_NATIVE_GT_SOURCES = frozenset(s["name"] for s in SOURCES if s["native_gt"])
FAMILIES = ("v135", "n2470", "n600", "n50", "n24120")
assert set(_FAMILY_OF_SOURCE.values()) == set(FAMILIES)
assert len(SOURCES) == 22


# ---------------------------------------------------------------------------
# Fast NPD1 reader
# ---------------------------------------------------------------------------
FILE_BYTES = 74824
HEADER_BYTES = 64
FRAME_BYTES = 9344
FRAME_HEADER = 64
WIN_BYTES = 580
N_WINDOWS = 16
FH_FMT = "<4sIQHHhhhhIIIHHHBBiiHHI"
WIN_META_FMT = "<HHHHBBBBHH11i"
_FH = struct.Struct(FH_FMT)
_WM = struct.Struct(WIN_META_FMT)
assert _FH.size == FRAME_HEADER and _WM.size == 60


def _decode_fast(raw: bytes):
    """Return list of (lens_pos, [window or None]*16) for one NPD1 file."""
    if len(raw) != FILE_BYTES or raw[:4] != b"NPD1":
        raise ValueError(f"not a valid NPD1 file (len={len(raw)})")
    n_frames = struct.unpack_from("<I", raw, 12)[0]
    if not (1 <= n_frames <= 8):
        raise ValueError(f"bad n_frames {n_frames}")
    out = []
    for fi in range(n_frames):
        fo = HEADER_BYTES + fi * FRAME_BYTES
        fh = _FH.unpack_from(raw, fo)
        n_win = fh[15]
        lens_pos = fh[17]
        wins = []
        for wi in range(N_WINDOWS):
            if wi >= n_win:
                wins.append(None)
                continue
            woff = fo + FRAME_HEADER + wi * WIN_BYTES
            meta = _WM.unpack_from(raw, woff)
            L = np.frombuffer(raw, dtype="<i4", count=65, offset=woff + 60).copy()
            R = np.frombuffer(raw, dtype="<i4", count=65, offset=woff + 320).copy()
            wins.append((int(meta[6]), int(meta[14]), L, R))
        out.append((int(lens_pos), wins))
    return out


def load_frames(directory: pathlib.Path, source: str, idx_set,
                gt_fn=_v2_gt, role: str = "train",
                skip_zero_pos: bool = False) -> list:
    """Decode files whose numeric index is in idx_set (strictly filtered).

    role: "train" or "heldout"; train/heldout file paths must never intersect
    and a held-out load must return > 0 frames.  skip_zero_pos drops frames
    whose encoder lens_pos == 0 (no encoder truth).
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
        for fr_i, (lens_pos, raw_wins) in enumerate(_decode_fast(path.read_bytes())):
            if skip_zero_pos and lens_pos == 0:
                continue
            wins = []
            for wd in raw_wins:
                if wd is None:
                    wins.append(dict(L=np.zeros(65, np.int32),
                                     R=np.zeros(65, np.int32),
                                     state_D=3, disparity_q8=P.INVALID_DISPARITY,
                                     empty=True))
                    continue
                state_d, disp_q8, L, R = wd
                empty = not (L.max() > L.min() and R.max() > R.min())
                wins.append(dict(L=L, R=R, state_D=int(state_d),
                                 disparity_q8=int(disp_q8), empty=bool(empty)))
            gt = gt_fn(fi, lens_pos)
            frames.append(dict(source=source, file_idx=fi, frame_idx=fr_i,
                               lens_pos=int(lens_pos),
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
    """All training frames from every source (train files only)."""
    frames = []
    for s in SOURCES:
        frames += load_frames(s["dir"], s["name"], s["train"](), s["gt_fn"],
                              "train", s["skip_zero"])
    return frames


# ---------------------------------------------------------------------------
# Family-balanced probabilities
# ---------------------------------------------------------------------------
def family_probs(fams, base=None) -> np.ndarray:
    """float64 per-item probabilities (sum 1): each family present gets equal
    total mass; inside a family mass is proportional to ``base`` (default 1)."""
    fams = np.asarray(list(fams))
    n = len(fams)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    b = np.ones(n, dtype=np.float64) if base is None else np.asarray(base, np.float64)
    p = np.zeros(n, dtype=np.float64)
    for f in np.unique(fams):
        m = fams == f
        s = b[m].sum()
        p[m] = (b[m] / s) if s > 0 else (1.0 / m.sum())
    return p / p.sum()


def _fam(fr) -> str:
    return _FAMILY_OF_SOURCE[fr["source"]]


# ---------------------------------------------------------------------------
# Pools
# ---------------------------------------------------------------------------
def _build_clean_pool(D, frames):
    feats, mirr, disp, fams = [], [], [], []
    for fr in frames:
        fam = _fam(fr)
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
            fams.append(fam)
    return (np.stack(feats).astype(np.uint8), np.stack(mirr).astype(np.uint8),
            np.array(disp, dtype=np.float32), fams)


def build_clean_pool(D, frames=None):
    """v135_clean_pool: (feats[N,4,65], mirrored feats, disp[N]) from train files."""
    if frames is None:
        frames = load_train_frames()
    x, m, d, _f = _build_clean_pool(D, frames)
    return x, m, d


def build_clean_frame_pool(D, frames=None, min_valid: int = 6):
    """Real clean 16-window frames (n_valid >= min_valid), original + mirrored.
    Returns feats/disp/mask plus families[N] and family-balanced probs[N]."""
    if frames is None:
        frames = load_train_frames()
    F_, DISP, MASK, FAM = [], [], [], []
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
            FAM.append(_fam(fr))
    if not F_:
        return dict(feats=np.zeros((0, 16, 4, 65), np.uint8),
                    disp=np.zeros((0, 16), np.float32),
                    mask=np.zeros((0, 16), np.float32),
                    families=np.zeros(0, dtype="<U8"),
                    probs=np.zeros(0, np.float64))
    return dict(feats=np.stack(F_).astype(np.uint8), disp=np.stack(DISP),
                mask=np.stack(MASK), families=np.array(FAM),
                probs=family_probs(FAM))


def _tier(ag: float) -> float:
    if ag <= 26.0:
        return 0.92
    if ag <= 42.0:
        return 0.82
    return 0.68


def build_enc_d3_frame_pool(D, frames):
    """v135_enc_d3_frame_pool: encoder-truth supervised 16-window frames."""
    F_, DISP, MASK, Q, V, W, FAM = [], [], [], [], [], [], []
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
            FAM.append(_fam(fr))
    probs = family_probs(FAM, W)
    return dict(feats=np.stack(F_).astype(np.uint8), disp=np.stack(DISP),
                mask=np.stack(MASK), q=np.stack(Q), v=np.stack(V),
                prob=probs, probs=probs, families=np.array(FAM))


def build_bokeh_neg_frame_pool(D, frames):
    """v135_bokeh_neg_frame_pool: |gt| >= 75 px pure bokeh frames."""
    F_, FAM = [], []
    for fr in frames:
        if fr["gt_disp"] is None or abs(fr["gt_disp"]) < 75.0:
            continue
        for mirror in (False, True):
            F_.append(_frame_feats(fr["windows"], D, mirror))
            FAM.append(_fam(fr))
    if not F_:
        return dict(feats=np.zeros((0, 16, 4, 65), np.uint8),
                    families=np.zeros(0, dtype="<U8"),
                    probs=np.zeros(0, np.float64))
    return dict(feats=np.stack(F_).astype(np.uint8), families=np.array(FAM),
                probs=family_probs(FAM))


def build_all_pools(D) -> dict:
    frames = load_train_frames()
    cx, cm, cd, cfam = _build_clean_pool(D, frames)
    return dict(
        clean=(cx, cm, cd),                    # backward-compatible 3-tuple
        clean_probs=family_probs(cfam),
        clean_families=np.array(cfam),
        enc=build_enc_d3_frame_pool(D, frames),
        bokeh=build_bokeh_neg_frame_pool(D, frames),
        clean_frames=build_clean_frame_pool(D, frames),
    )


# ---------------------------------------------------------------------------
# Zero-leakage blind evaluation
# ---------------------------------------------------------------------------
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


# Reported blind groups (in print order); b2_old only contributes to "combined".
_REPORT_GROUPS = ["v2_mid", "v2_close", "n24_24mm", "n2470_70_f4", "n600_all",
                  "n50_f18", "n50_f28", "n50_f4_f56", "n24120_f4", "n24120_f56"]


def evaluate_heldout(exp: dict, D, infer_frame_int8) -> dict:
    """Blind test on held-out files of all 22 sources (encoder truth), reported
    per eval group and as "combined" over all held-out windows."""
    frames = []
    for s in SOURCES:
        f = load_frames(s["dir"], s["name"], s["held"], s["gt_fn"], "heldout",
                        s["skip_zero"])
        assert len(f) > 0, f"{s['name']} held-out set empty"
        frames += f
    assert not (_SEEN["train"] & _SEEN["heldout"]), "train / held-out leakage"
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
            if fr["source"] in _NATIVE_GT_SOURCES and _valid_label(w):
                wgt = w["disparity_q8"] / 256.0
            sok = (np.sign(pred) == np.sign(wgt)) if abs(wgt) > 1e-9 else abs(pred) < 0.5
            recs.append((abs(wgt), abs(pred - wgt), bool(sok),
                         bool(q >= 128 and v >= 128), q, v, w["state_D"] >= 3,
                         batch))
    assert len(recs) > 0, "blind set produced no windows"
    by_batch = {}
    for g in _REPORT_GROUPS:
        by_batch[g] = _bin_report([r for r in recs if r[7] == g])
    by_batch["combined"] = _bin_report(recs)
    return dict(
        held_out_n24_files=sorted(HELD_OUT_N24),
        held_out_v2_files=sorted(HELD_OUT_V2),
        held_out_v2b2_files=sorted(HELD_OUT_V2B2),
        held_out_b2_files=list(B2_TEST),
        held_out_files_by_source={s["name"]: sorted(s["held"]) for s in SOURCES},
        n_frames=len(frames),
        n_windows=len(recs),
        bins=by_batch["combined"],
        by_batch=by_batch,
    )
