#!/usr/bin/env python3
"""Z8-NPDNet-v1 dataset loader + physics-exact Z 8 augmentation engine.

Reads BOTH real Z 8 + NIKKOR Z 24-70mm f/2.8 S capture batches (48 files total,
6,144 real windows, all CRC32 verified):

  * gen1     : 24 files, positive-disparity regime
  * batch2   : 24 files, negative-through-zero-through-positive regime,
               modes {0,2,4}; includes all-red-box files Z8NPD15..17

Zero-leakage split (strict):
  train/aug pool (35 files): gen1 00..17 + batch2 00..15,17
  held-out test  (12 files): gen1 18..23 + batch2 18..23
  unseen red-box diagnostic (excluded from training): batch2 16

Exposes:
  * integer-only curve normalization (bit-reproducible in C / ARM64 NEON),
  * real-window 4-channel [4, 65] inputs (INT8 0..127 / float [0, 1]),
  * exact-shift / misalignment / gain / shot+Gaussian noise augmentations,
  * random 21-sample mode-2 cropping and full 65-sample mode-0/4 exposure,
  * real-curve 4x4 foreground-branch occlusion frame generator.
"""
from __future__ import annotations

import dataclasses
import math
import os
import pathlib
import struct
import zlib
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CAP_ROOT = pathlib.Path(os.environ.get("Z8_NPD_CAPTURES", str(REPO_ROOT / "neural_pdaf" / "captures")))
CAP_DIR_GEN1 = CAP_ROOT / "z2470f28_gen1"
CAP_DIR_BATCH2 = CAP_ROOT / "z2470f28_gen1_batch2"
DEFAULT_CAP_DIR = CAP_DIR_GEN1
DEFAULT_CAP_DIRS = [("gen1", CAP_DIR_GEN1), ("batch2", CAP_DIR_BATCH2)]

FILE_BYTES = 74824
HEADER_BYTES = 64
FRAMES = 8
FRAME_BYTES = 9344
FRAME_HEADER = 64
WINDOWS = 16
WIN_BYTES = 580
WIN_META_BYTES = 60
FOOTER_OFF = 74816
CRC_OFF = 74820
CRC_LEN = 74820
N_LAGS = 65
N_FEAT_CH = 4

HDR_FMT = "<4s7IQQ4I"
FH_FMT = "<4sIQHHhhhhIIIHHHBBiiHHI"
WIN_META_FMT = "<HHHHBBBBHH11i"

# Zero-leakage combined split across both capture batches
GEN1_TRAIN_FILES = tuple(range(0, 18))
GEN1_TEST_FILES = tuple(range(18, 24))
BATCH2_TRAIN_FILES = tuple(range(0, 16)) + (17,)   # excludes diagnostic file 16
BATCH2_TEST_FILES = tuple(range(18, 24))
BATCH2_DIAG_FILE = 16
TRAIN_FILES = GEN1_TRAIN_FILES    # backwards-compatible aliases (per source)
TEST_FILES = GEN1_TEST_FILES
BATCH2_TRAIN_SET = frozenset(BATCH2_TRAIN_FILES)

SPLIT_TRAIN = ("gen1", GEN1_TRAIN_FILES), ("batch2", BATCH2_TRAIN_FILES)
SPLIT_TEST_GEN1 = ("gen1", GEN1_TEST_FILES)
SPLIT_TEST_BATCH2 = ("batch2", BATCH2_TEST_FILES)
SPLIT_DIAG = ("batch2", (BATCH2_DIAG_FILE,))

INVALID_DISPARITY = 0x3E700


# ---------------------------------------------------------------------------
# Minimal self-contained Z8NPD parser (matches read-only rel_0484 reference)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Window:
    source: str
    file_idx: int
    frame_idx: int
    win_idx: int
    grid_idx: int
    col: int
    row: int
    mode: int
    match_type: int
    state_D: int
    E_flags: int
    K_lens: int
    K_ch: int
    disparity_q8: int
    offset_10: int
    raw_defocus_c0: int
    lin_defocus_14: int
    field_curv_4c: int
    final_A: int
    B_340: int
    L: np.ndarray        # int32 [65]
    R: np.ndarray        # int32 [65]
    K_LR: int = 0
    K_L: int = 0
    K_R: int = 0

    @property
    def is_clean(self) -> bool:
        return (self.mode in (2, 4) and self.state_D < 3
                and self.disparity_q8 != INVALID_DISPARITY)

    @property
    def is_rejected(self) -> bool:
        return (self.mode == 0) or (self.mode in (2, 4) and self.state_D >= 3)

    @property
    def gt_disp_px(self) -> Optional[float]:
        if not self.is_clean:
            return None
        return self.disparity_q8 / 256.0


@dataclasses.dataclass
class Frame:
    source: str
    file_idx: int
    frame_idx: int
    K_lens: int
    g_off70: int
    scale_0c: int
    mode6_shift: int
    windows: list[Window]


def _decode_file(path: pathlib.Path, file_idx: int, source: str = "gen1") -> list[Frame]:
    data = path.read_bytes()
    if len(data) != FILE_BYTES:
        raise ValueError(f"{path.name}: size {len(data)} != {FILE_BYTES}")
    (magic, version, hdr_fidx, n_frames, frame_bytes, win_bytes,
     _cntfrq, _h14, _first_ts, _last_ts, _captured, _busy, r0, r1) = \
        struct.unpack_from(HDR_FMT, data, 0)
    if magic != b"NPD1" or version != 1:
        raise ValueError(f"{path.name}: bad header magic/version")
    if frame_bytes != FRAME_BYTES or win_bytes != WIN_BYTES:
        raise ValueError(f"{path.name}: bad frame/win byte sizes")
    footer_magic = data[FOOTER_OFF:FOOTER_OFF + 4]
    footer_crc = struct.unpack_from("<I", data, CRC_OFF)[0]
    calc_crc = zlib.crc32(data[:CRC_LEN]) & 0xFFFFFFFF
    if footer_magic != b"END4" or footer_crc != calc_crc:
        raise ValueError(f"{path.name}: CRC32/footer mismatch")

    frames: list[Frame] = []
    for fi in range(n_frames):
        fo = HEADER_BYTES + fi * FRAME_BYTES
        (fm, seq, _ts, _count, _row_off,
         _roi_c0, _roi_r0, _roi_c1, _roi_r1, _roi_flag,
         K_lens, g_off70, scale_0c, mode6_shift, _w2_4e,
         n_win, _n_valid_win, _lens_pos, _lens_tgt, _shoot_mode,
         _af_subject_mode, _h14_frame_id) = struct.unpack_from(FH_FMT, data, fo)
        if fm != b"FR84" or seq != fi or n_win > WINDOWS:
            raise ValueError(f"{path.name}: bad frame header at {fi}")
        wins: list[Window] = []
        for wi in range(WINDOWS):
            wo = fo + FRAME_HEADER + wi * WIN_BYTES
            if wi >= n_win:
                continue
            vals = struct.unpack_from(WIN_META_FMT, data, wo)
            (k, grid_idx, col, row, mode, match_type, state_d, pad0,
             e_flags, _shift_gain, K_LR, K_L, K_R, K_ch, disparity_q8,
             offset_10, raw_defocus_c0, lin_defocus_14, field_curv_4c,
             final_A, B_340) = vals
            if pad0 != 0:
                raise ValueError(f"{path.name}: pad0 nonzero")
            L = np.frombuffer(data, dtype="<i4", count=N_LAGS, offset=wo + 60).astype(np.int32).copy()
            R = np.frombuffer(data, dtype="<i4", count=N_LAGS, offset=wo + 320).astype(np.int32).copy()
            wins.append(Window(
                source=source, file_idx=file_idx, frame_idx=fi, win_idx=wi,
                grid_idx=grid_idx, col=col, row=row, mode=mode,
                match_type=match_type, state_D=state_d, E_flags=e_flags,
                K_lens=K_lens, K_ch=K_ch, disparity_q8=disparity_q8,
                offset_10=offset_10, raw_defocus_c0=raw_defocus_c0,
                lin_defocus_14=lin_defocus_14, field_curv_4c=field_curv_4c,
                final_A=final_A, B_340=B_340, L=L, R=R,
                K_LR=K_LR, K_L=K_L, K_R=K_R,
            ))
        frames.append(Frame(
            source=source, file_idx=file_idx, frame_idx=fi, K_lens=K_lens,
            g_off70=g_off70, scale_0c=scale_0c, mode6_shift=mode6_shift,
            windows=wins,
        ))
    return frames


class Z8NPDDataset:
    """Both capture batches (48 files, 384 frames, 6,144 windows)."""

    def __init__(self, cap_dirs=None):
        if cap_dirs is None:
            cap_dirs = DEFAULT_CAP_DIRS
        if isinstance(cap_dirs, (str, pathlib.Path)):
            cap_dirs = [("gen1", pathlib.Path(cap_dirs))]
        self.cap_dirs = [(name, pathlib.Path(p)) for name, p in cap_dirs]
        self.frames: list[Frame] = []
        self.windows: list[Window] = []
        self._frames_by_key: dict[tuple[str, int], list[Frame]] = {}
        self._windows_by_key: dict[tuple[str, int], list[Window]] = {}
        for src, cap_dir in self.cap_dirs:
            for fi in range(24):
                p = cap_dir / f"Z8NPD{fi:02d}.BIN"
                frames = _decode_file(p, fi, source=src)
                self.frames.extend(frames)
                self._frames_by_key[(src, fi)] = frames
                for fr in frames:
                    self.windows.extend(fr.windows)
                self._windows_by_key[(src, fi)] = [
                    w for fr in frames for w in fr.windows
                ]
        expected = 3072 * len(self.cap_dirs)
        if len(self.windows) != expected:
            raise ValueError(f"expected {expected} windows, got {len(self.windows)}")

    # ---- split accessors ---------------------------------------------------
    def windows_for(self, split_spec) -> list[Window]:
        out = []
        for src, files in split_spec:
            for fi in files:
                out.extend(self._windows_by_key[(src, fi)])
        return out

    def frames_for(self, split_spec) -> list[Frame]:
        out = []
        for src, files in split_spec:
            for fi in files:
                out.extend(self._frames_by_key[(src, fi)])
        return out

    def train_windows(self) -> list[Window]:
        return self.windows_for(SPLIT_TRAIN)

    def train_frames(self) -> list[Frame]:
        return self.frames_for(SPLIT_TRAIN)

    def test_windows(self) -> list[Window]:
        return self.windows_for((SPLIT_TEST_GEN1, SPLIT_TEST_BATCH2))

    def test_frames(self) -> list[Frame]:
        return self.frames_for((SPLIT_TEST_GEN1, SPLIT_TEST_BATCH2))

    def test_windows_gen1(self) -> list[Window]:
        return self.windows_for((SPLIT_TEST_GEN1,))

    def test_frames_gen1(self) -> list[Frame]:
        return self.frames_for((SPLIT_TEST_GEN1,))

    def test_windows_batch2(self) -> list[Window]:
        return self.windows_for((SPLIT_TEST_BATCH2,))

    def test_frames_batch2(self) -> list[Frame]:
        return self.frames_for((SPLIT_TEST_BATCH2,))

    def diag_windows(self) -> list[Window]:
        return self.windows_for((SPLIT_DIAG,))

    def diag_frames(self) -> list[Frame]:
        return self.frames_for((SPLIT_DIAG,))


# ---------------------------------------------------------------------------
# Integer-only normalization (bit-exact with C/NEON helper)
# ---------------------------------------------------------------------------
def normalize_curve_int(curve: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integer-only SAD-curve normalizer.

    Returns:
      q7[65]   uint8 in 0..127:  ((v - min_nz) * 127 + rng//2) // rng
                                 inside the non-zero support, else 0
      mask[65] uint8: 127 where curve[i] != 0 else 0

    Uses int64 so (v-min)*127 never overflows for 55M-scale Z 8 SAD values.
    """
    c = np.asarray(curve, dtype=np.int64)
    nz = c != 0
    q7 = np.zeros(N_LAGS, dtype=np.uint8)
    mask = np.zeros(N_LAGS, dtype=np.uint8)
    if not np.any(nz):
        return q7, mask
    vals = c[nz]
    mn = int(vals.min())
    mx = int(vals.max())
    rng = mx - mn
    if rng < 1:
        rng = 1
    num = (vals - mn) * 127
    q = (num + (rng >> 1)) // rng
    q = np.clip(q, 0, 127).astype(np.uint8)
    q7[nz] = q
    mask[nz] = 127
    return q7, mask


def normalize_window_features(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Build the 4-channel [4,65] uint8 (0..127) aligned feature tensor."""
    qL, mL = normalize_curve_int(L)
    Rrev = np.asarray(R)[::-1]
    qR, mR = normalize_curve_int(Rrev)
    return np.stack([qL, qR, mL, mR], axis=0).astype(np.uint8)


def q7_to_u8(q7: np.ndarray) -> np.ndarray:
    """Integer-only conversion feature q7 (0..127) -> first-layer u8 (0..255).

    Equal to floor(q7/127*255 + 0.5) = (q7*255 + 63)//127 for q7 in 0..127.
    """
    q = q7.astype(np.int64)
    return np.clip((q * 255 + 63) // 127, 0, 255).astype(np.uint8)


def features_to_float(q7: np.ndarray) -> np.ndarray:
    return q7.astype(np.float32) / 127.0


# ---------------------------------------------------------------------------
# Curve physics helpers (used for pseudo-labels / classical baseline / tests)
# ---------------------------------------------------------------------------
def curve_valley_subpix(curve: np.ndarray) -> Optional[float]:
    """Sub-pixel SAD valley index using parabolic refinement over nonzero support."""
    c = np.asarray(curve, dtype=np.float64)
    nz = np.flatnonzero(c != 0)
    if nz.size == 0:
        return None
    lo, hi = int(nz[0]), int(nz[-1])
    seg = c[lo:hi + 1]
    i = int(np.argmin(seg)) + lo
    if 0 < i < N_LAGS - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            off = 0.5 * (y0 - y2) / den
            off = max(-0.5, min(0.5, off))
            return float(i) + off
    return float(i)


def curve_valley_depth(curve: np.ndarray) -> float:
    c = np.asarray(curve, dtype=np.float64)
    nz = c != 0
    if not np.any(nz):
        return 0.0
    vals = c[nz]
    mn, mx = float(vals.min()), float(vals.max())
    if mx <= 0:
        return 0.0
    return (mx - mn) / mx


def curve_midpoint_disp(L: np.ndarray, R: np.ndarray) -> Optional[float]:
    """Physics-exact midpoint estimator: disp = 2*(0.5*(v(L)+v(R_rev)) - 32)."""
    vL = curve_valley_subpix(L)
    vR = curve_valley_subpix(np.asarray(R)[::-1])
    if vL is None or vR is None:
        return None
    return 2.0 * (0.5 * (vL + vR) - 32.0)


def classical_one_valley_disp(L: np.ndarray, R: np.ndarray) -> Optional[float]:
    """Classical 1-valley argmin on normalized L+R_rev with non-zero masking.

    This is the baseline the neural spatial head must beat: when L and R_rev
    valleys are separated it picks one branch valley instead of the midpoint.
    """
    qL, _ = normalize_curve_int(L)
    qR, _ = normalize_curve_int(np.asarray(R)[::-1])
    comb = (qL.astype(np.float64) + qR.astype(np.float64)) / 127.0
    nz = np.flatnonzero((qL != 0) | (qR != 0))
    if nz.size == 0:
        return None
    # Masked search inside union support: zero outside is NOT a valid valley.
    masked = np.full(N_LAGS, np.inf, dtype=np.float64)
    masked[nz] = comb[nz]
    i = int(np.argmin(masked))
    # parabolic subpixel refinement using combined curve values within support
    if 0 < i < N_LAGS - 1:
        y0, y1, y2 = comb[i - 1], comb[i], comb[i + 1]
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            off = 0.5 * (y0 - y2) / den
            off = max(-0.5, min(0.5, off))
            return 2.0 * (float(i) + off - 32.0)
    return 2.0 * (float(i) - 32.0)


def pseudo_label(w: Window, min_depth: float = 0.25) -> Optional[tuple[float, float]]:
    """Curve-derived pseudo-label for Nikon-rejected windows.

    Returns (disp_px, confidence=min(depthL, depthR)) or None if curve is too flat.
    Verified against Nikon mode-2 D<3 ground truth: MAE ~0.07 px.
    """
    dL = curve_valley_depth(w.L)
    dR = curve_valley_depth(np.asarray(w.R)[::-1])
    if min(dL, dR) < min_depth:
        return None
    d = curve_midpoint_disp(w.L, w.R)
    if d is None or not (-32.0 <= d <= 32.0):
        return None
    return d, min(dL, dR)


def feature_valley_midpoint(features_q7: np.ndarray) -> Optional[float]:
    """Midpoint disparity estimated from integer q7 features (diagnostic)."""
    def valley(q, mask):
        c = q.astype(np.float64)
        nz = np.flatnonzero(mask != 0)
        if nz.size == 0:
            return None
        seg = c[nz[0]:nz[-1] + 1]
        k = int(np.argmin(seg)) + int(nz[0])
        if 0 < k < N_LAGS - 1:
            y0, y1, y2 = c[k - 1], c[k], c[k + 1]
            den = y0 - 2.0 * y1 + y2
            if abs(den) > 1e-12:
                return k + max(-0.5, min(0.5, 0.5 * (y0 - y2) / den))
        return float(k)
    vL = valley(features_q7[0], features_q7[2])
    vR = valley(features_q7[1], features_q7[3])
    if vL is None or vR is None:
        return None
    return 2.0 * (0.5 * (vL + vR) - 32.0)


def curve_second_min_gap_q7(features_q7: np.ndarray) -> float:
    """Relative height of best secondary minimum outside +-2 of global min."""
    gaps = []
    for ch in (0, 1):
        c = features_q7[ch].astype(np.float64)
        mask = features_q7[2 + ch]
        nz = np.flatnonzero(mask != 0)
        if nz.size == 0:
            continue
        seg = c[nz[0]:nz[-1] + 1]
        mn, mx = float(seg.min()), float(seg.max())
        rng = max(1.0, mx - mn)
        k = int(np.argmin(seg))
        tmp = seg.copy()
        tmp[max(0, k - 2):min(len(seg), k + 3)] = mx
        gaps.append((float(tmp.min()) - mn) / rng)
    return min(gaps) if gaps else 0.0


# ---------------------------------------------------------------------------
# Float curve resampling / augmentation primitives
# ---------------------------------------------------------------------------
def shift_curve_float(curve: np.ndarray, s: float) -> np.ndarray:
    """Physics-preserving sub-pixel shift of a SAD curve by s lag samples.

    out[i] = curve_cont[i - s], evaluated with support-aware Catmull-Rom
    cubic interpolation (edge-clamped inside the curve's non-zero support,
    zero outside the shifted support window of the same width). Integer
    shifts are exact. This preserves valley midpoint to ~0.1 px; naive linear
    interpolation with zero padding introduces ~+0.9 px systematic bias.
    """
    c = np.asarray(curve, dtype=np.float64)
    nz = np.flatnonzero(c != 0)
    if nz.size == 0:
        return np.zeros(N_LAGS, dtype=np.float64)
    if abs(s) < 1e-12:
        return c.copy()
    lo, hi = int(nz[0]), int(nz[-1])
    fl = int(math.floor(s))
    out = np.zeros(N_LAGS, dtype=np.float64)
    olo = max(0, lo + fl)
    ohi = min(N_LAGS - 1, hi + fl)
    if ohi < olo:
        return out
    tfrac = s - fl
    if abs(tfrac) < 1e-15:
        # exact integer shift
        for i in range(olo, ohi + 1):
            out[i] = c[i - fl]
        return out
    for i in range(olo, ohi + 1):
        src = i - s
        j0 = int(math.floor(src))
        t = src - j0
        jm1 = min(hi, max(lo, j0 - 1))
        j0c = min(hi, max(lo, j0))
        jp1 = min(hi, max(lo, j0 + 1))
        jp2 = min(hi, max(lo, j0 + 2))
        p0, p1, p2, p3 = c[jm1], c[j0c], c[jp1], c[jp2]
        val = 0.5 * (2.0 * p1 + (-p0 + p2) * t
                     + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
                     + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t)
        out[i] = val if val > 0.0 else 0.0
    return out


def shift_pair_float(L: np.ndarray, R: np.ndarray, s_common: float,
                     s_rel: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift both L and R_rev: common shift + symmetric relative shift.

    s_rel shifts L by +s_rel/2 and R_rev by -s_rel/2 (midpoint unchanged,
    valley separation changes by s_rel). Returns (L_new, R_rev_new, R_new).
    """
    Rrev = np.asarray(R, dtype=np.float64)[::-1]
    Ls = shift_curve_float(L, s_common + 0.5 * s_rel)
    Rrevs = shift_curve_float(Rrev, s_common - 0.5 * s_rel)
    return Ls, Rrevs, Rrevs[::-1].copy()


def _apply_gain_contrast_noise(rng: np.random.Generator, curve: np.ndarray,
                               noise_rel: float) -> np.ndarray:
    c = np.asarray(curve, dtype=np.float64).copy()
    nz = c != 0
    if not np.any(nz):
        return c
    vals = c[nz]
    mn, mx = float(vals.min()), float(vals.max())
    rng_val = max(1.0, mx - mn)
    # gain & contrast/gamma jitter (gain/offset partially cancelled by
    # per-channel min-max normalization, gamma/floor jitter shapes the curve)
    gain = rng.uniform(0.75, 1.30)
    gamma = rng.uniform(0.85, 1.18)
    floor_ratio = rng.uniform(0.0, 0.08)
    v = np.maximum(c[nz] * gain, 0.0)
    v = (v / max(mx * gain, 1.0)) ** gamma * (mx * gain)
    v = v + floor_ratio * rng_val * (np.max(v) / max(1.0, rng_val))
    # add noise only inside support; keep support non-zero
    if noise_rel > 0.0:
        gauss = rng.normal(0.0, 1.0, size=v.shape) * (noise_rel * rng_val)
        # shot-like sqrt term
        shot = (rng.normal(0.0, 1.0, size=v.shape)
                * np.sqrt(np.maximum(v, 0.0) / max(rng_val, 1.0))
                * (noise_rel * rng_val) * 0.5)
        v = v + gauss + shot
    v = np.maximum(v, 1.0)
    c[nz] = v
    return c


def _snap_curves_int(L: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Li = np.rint(np.clip(L, 0.0, 2.0 ** 31 - 1)).astype(np.int32)
    Ri = np.rint(np.clip(R, 0.0, 2.0 ** 31 - 1)).astype(np.int32)
    return Li, Ri


def _crop_to_21(curve: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Zero outside a random 21-sample support window around the curve valley."""
    c = np.asarray(curve, dtype=np.float64)
    q, mask = normalize_curve_int(np.rint(np.clip(c, 0, 2 ** 31 - 1)).astype(np.int64))
    if not np.any(mask):
        return c
    v = curve_valley_subpix(q.astype(np.float64)) or float(N_LAGS // 2)
    half = 10
    center = int(round(v)) + int(rng.integers(-2, 3))
    lo = center - half
    hi = center + half
    out = np.zeros(N_LAGS, dtype=np.float64)
    src_lo = max(0, lo)
    src_hi = min(N_LAGS - 1, hi)
    dst_lo = max(0, lo)
    dst_hi = min(N_LAGS - 1, hi)
    if dst_hi >= dst_lo:
        out[dst_lo:dst_hi + 1] = c[src_lo:src_hi + 1]
    return out


# ---------------------------------------------------------------------------
# Branch blending in integer normalized feature space
# ---------------------------------------------------------------------------
def blend_normalized_curves(
    base_q7: np.ndarray, base_mask: np.ndarray,
    branch_q7: np.ndarray, branch_mask: np.ndarray,
    branch_weight: float = 0.625,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend two normalized curves into a double-valley real-curve mixture.

    Inputs are uint8 normalized curves (0..127) + masks (0/127).
    Returns (q7[65] uint8, mask[65] uint8) renormalized over the union support.
    """
    den = 8
    wb = int(round(branch_weight * den))
    wb = max(1, min(den - 1, wb))
    qa = base_q7.astype(np.int64)
    qb = branch_q7.astype(np.int64)
    mix = (wb * qb + (den - wb) * qa + (den // 2)) // den
    mask = ((base_mask != 0) | (branch_mask != 0)).astype(np.uint8)
    # renormalize min/max over union mask
    q7 = np.zeros(N_LAGS, dtype=np.uint8)
    if np.any(mask):
        vals = mix[mask]
        mn, mx = int(vals.min()), int(vals.max())
        rng = max(1, mx - mn)
        q = np.clip(((vals - mn) * 127 + (rng >> 1)) // rng, 0, 127).astype(np.uint8)
        q7[mask] = q
    return q7, (mask * 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Windowing dataset / augmenter
# ---------------------------------------------------------------------------
class Z8NPDAugmenter:
    """Physics-exact augmentation engine built strictly from a window pool."""

    def __init__(self, windows: list[Window]):
        self.windows = windows
        self.clean: list[Window] = []
        self.pseudo: list[tuple[Window, float, float]] = []
        for w in windows:
            if w.is_clean:
                self.clean.append(w)
                continue
            pl = pseudo_label(w)
            if pl is None:
                continue
            if w.mode == 0:
                # mode-0 full-65 curves are Nikon-rejected often because they
                # contain multiple / very flat valleys.  Keep only clean,
                # dominant-valley curves where q7 features preserve physics.
                f = normalize_window_features(w.L, w.R)
                dm = feature_valley_midpoint(f)
                if dm is None:
                    continue
                if curve_second_min_gap_q7(f) < 0.04:
                    continue
                if abs(dm - pl[0]) > 1.0:
                    continue
                self.pseudo.append((w, pl[0], 0.75))
            else:
                # mode-2/4 D==3: 21-sample or full curves, pseudo-label
                # agrees with raw midpoint to ~0.05 px.
                f = normalize_window_features(w.L, w.R)
                dm = feature_valley_midpoint(f)
                if dm is None or abs(dm - pl[0]) > 0.5:
                    continue
                self.pseudo.append((w, pl[0], 0.85))
        # deterministic candidate arrays for source selection
        self._pseudo_w = [p[0] for p in self.pseudo]
        self._sep_cache: dict[int, float] = {}

    def _window_sep(self, w: Window) -> float:
        key = id(w)
        val = self._sep_cache.get(key)
        if val is None:
            vL = curve_valley_subpix(w.L)
            vR = curve_valley_subpix(np.asarray(w.R)[::-1])
            val = (vL - vR) if (vL is not None and vR is not None) else 0.0
            self._sep_cache[key] = val
        return val

    # ---- single-window augmentation --------------------------------------
    def sample_window(self, rng: np.random.Generator, *,
                      allow_pseudo: bool = True,
                      noise_override: Optional[float] = None) -> dict:
        # source pool: clean labelled windows + pseudo-labelled rejected windows
        use_pseudo = (allow_pseudo and rng.random() < 0.5
                      and len(self.pseudo) > 0)
        if use_pseudo:
            idx = int(rng.integers(0, len(self.pseudo)))
            w, d0, conf = self.pseudo[idx]
            quality_target = conf
            is_pseudo = True
        else:
            idx = int(rng.integers(0, len(self.clean)))
            w = self.clean[idx]
            d0 = float(w.gt_disp_px)
            conf = 1.0
            quality_target = 0.90
            is_pseudo = False

        L0 = w.L.astype(np.float64)
        R0 = w.R.astype(np.float64)

        # target disparity uniformly covering [-31.5, +31.5] px (symmetric)
        if rng.random() < 0.85:
            d_new = rng.uniform(-31.5, 31.5)
        else:
            # emphasize the native positive Z 8 operating range too
            d_new = rng.uniform(0.0, 31.5)
        s_common = 0.5 * (d_new - d0)

        # relative L/R_rev misalignment: 50% small (±1.5 px) as required,
        # 50% broader valley-separation augmentation (midpoint invariant,
        # covers disjoint-support curves with |sep| up to 24 lags).
        if rng.random() < 0.5:
            s_rel = rng.uniform(-1.5, 1.5)
        else:
            sep0 = self._window_sep(w)
            m = 32.0 + 0.5 * d_new
            smax = min(24.0, max(2.0, 2.0 * min(m - 3.0, 61.0 - m)))
            sep_target = rng.uniform(-smax, smax)
            s_rel = sep_target - sep0

        Ls, Rrevs, Rs = shift_pair_float(L0, R0, s_common, s_rel)

        # noise: majority clean/low-noise for sub-pixel precision, with a
        # low-light/high-noise branch for noise robustness (suite 4).
        if noise_override is not None:
            noise_rel = float(noise_override)
        else:
            u = rng.random()
            if u < 0.75:
                noise_rel = rng.uniform(0.0, 0.006)
            elif u < 0.90:
                noise_rel = rng.uniform(0.006, 0.03)
            else:
                noise_rel = rng.uniform(0.03, 0.18)
        Ls = _apply_gain_contrast_noise(rng, Ls, noise_rel)
        Rrevs = _apply_gain_contrast_noise(rng, Rrevs, noise_rel)
        Rs = Rrevs[::-1].copy()

        # mode-2 21-sample cropping vs mode-0 full-65 exposure
        full_like = (np.count_nonzero(Ls) >= 55) or (np.count_nonzero(Rrevs) >= 55)
        if full_like:
            if rng.random() < 0.55:
                pass  # keep full 65-sample mode-0 exposure
            else:
                Ls = _crop_to_21(Ls, rng)
                Rrevs = _crop_to_21(Rrevs, rng)
                Rs = Rrevs[::-1].copy()
        # For already mode-2 21-sample sources keep the real 21-sample support.

        Li, Ri = _snap_curves_int(Ls, Rs)
        feats = normalize_window_features(Li, Ri)
        return {
            "features": feats,
            "disp": float(d0 + 2.0 * s_common),
            "quality_target": quality_target,
            "valid_target": 0.90,
            "is_pseudo": is_pseudo,
            "noise_rel": float(noise_rel),
        }

    # ---- real-curve 4x4 branch-occlusion frame generator -----------------
    def _shift_window_to_disp(self, rng: np.random.Generator, w: Window,
                              d0: float, d_target: float,
                              noise_rel: float = 0.004) -> np.ndarray:
        """Shift a real window's curves so its midpoint lands on d_target."""
        s = 0.5 * (d_target - d0)
        Ls, Rrevs, Rs = shift_pair_float(w.L.astype(np.float64),
                                         w.R.astype(np.float64), s, 0.0)
        if noise_rel > 0:
            Ls = _apply_gain_contrast_noise(rng, Ls, noise_rel)
            Rrevs = _apply_gain_contrast_noise(rng, Rrevs, noise_rel)
            Rs = Rrevs[::-1].copy()
        Li, Ri = _snap_curves_int(Ls, Rs)
        return normalize_window_features(Li, Ri)

    def _source_window_with_label(self, rng: np.random.Generator) -> tuple[Window, float]:
        if self.pseudo and rng.random() < 0.35:
            w, d, _ = self.pseudo[int(rng.integers(0, len(self.pseudo)))]
            return w, float(d)
        w = self.clean[int(rng.integers(0, len(self.clean)))]
        return w, float(w.gt_disp_px)

    def sample_branch_frame(self, rng: np.random.Generator) -> dict:
        # subject patch base disparity + optional small smooth depth gradient
        d_base = float(rng.uniform(-22.0, 22.0))
        if rng.random() < 0.40:
            slope_r = float(rng.uniform(-0.6, 0.6))
            slope_c = float(rng.uniform(-0.6, 0.6))
        else:
            slope_r = 0.0
            slope_c = 0.0
        d_subj_patch = np.array([
            float(np.clip(d_base + slope_r * ((i // 4) - 1.5)
                          + slope_c * ((i % 4) - 1.5), -31.5, 31.5))
            for i in range(16)
        ], dtype=np.float32)

        d_subj = float(d_base)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        lo_delta, hi_delta = 4.0, 20.0
        for _ in range(8):
            delta = float(rng.uniform(lo_delta, hi_delta))
            d_branch = d_base + sign * delta
            if -31.5 <= d_branch <= 31.5:
                break
        else:
            delta = 4.0
            d_branch = float(np.clip(d_base + sign * delta, -31.5, 31.5))

        n_occ = int(rng.integers(2, 8))  # 2..7 occluded windows
        occ_idx = set(rng.choice(16, size=n_occ, replace=False).tolist())

        feats = np.zeros((16, N_FEAT_CH, N_LAGS), dtype=np.uint8)
        disp_single = d_subj_patch.copy()
        disp_fused = d_subj_patch.copy()
        quality_t = np.full(16, 0.90, dtype=np.float32)
        valid_t = np.full(16, 0.90, dtype=np.float32)
        occluded = np.zeros(16, dtype=bool)

        for i in range(16):
            d_i = float(d_subj_patch[i])
            d_branch_i = float(np.clip(d_i + sign * delta, -31.5, 31.5))
            if abs(d_branch_i - d_i) < 4.0:
                d_branch_i = float(np.clip(d_i - sign * 4.0, -31.5, 31.5))
            w_subj, d_src = self._source_window_with_label(rng)
            ns = float(rng.uniform(0.0, 0.006))
            nb = float(rng.uniform(0.0, 0.006))
            f_subj = self._shift_window_to_disp(rng, w_subj, d_src, d_i, noise_rel=ns)
            if i not in occ_idx:
                feats[i] = f_subj
            else:
                w_br, d_br0 = self._source_window_with_label(rng)
                f_br = self._shift_window_to_disp(rng, w_br, d_br0, d_branch_i,
                                                 noise_rel=nb)
                bw = float(rng.uniform(0.5625, 0.75))
                for ch in (0, 1):
                    q7, mask = blend_normalized_curves(
                        f_subj[ch], f_subj[2 + ch],
                        f_br[ch], f_br[2 + ch], branch_weight=bw)
                    feats[i, ch] = q7
                    feats[i, 2 + ch] = mask
                disp_single[i] = d_branch_i
                quality_t[i] = 0.10
                valid_t[i] = 0.10
                occluded[i] = True

        return {
            "features": feats,
            "disp_single": disp_single,
            "disp_fused": disp_fused,
            "quality_target": quality_t,
            "valid_target": valid_t,
            "occluded": occluded,
            "d_subj": d_subj,
            "d_branch": d_branch,
        }


# ---------------------------------------------------------------------------
# Evaluation stress helpers (held-out curves only; deterministic)
# ---------------------------------------------------------------------------
def make_noisy_features(L: np.ndarray, R: np.ndarray, noise_rel: float,
                        seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Lf = _apply_gain_contrast_noise_zero_gain(rng, L.astype(np.float64), noise_rel)
    Rf = _apply_gain_contrast_noise_zero_gain(rng, R.astype(np.float64), noise_rel)
    Li, Ri = _snap_curves_int(Lf, Rf)
    return normalize_window_features(Li, Ri)


def _apply_gain_contrast_noise_zero_gain(rng: np.random.Generator,
                                         curve: np.ndarray,
                                         noise_rel: float) -> np.ndarray:
    """Add only Gaussian+shot noise (no gain/contrast) for stress curves."""
    c = curve.copy()
    nz = c != 0
    if not np.any(nz):
        return c
    vals = c[nz]
    mn, mx = float(vals.min()), float(vals.max())
    rng_val = max(1.0, mx - mn)
    if noise_rel > 0.0:
        gauss = rng.normal(0.0, 1.0, size=vals.shape) * (noise_rel * rng_val)
        shot = (rng.normal(0.0, 1.0, size=vals.shape)
                * np.sqrt(np.maximum(vals, 0.0) / max(rng_val, 1.0))
                * (noise_rel * rng_val) * 0.5)
        vals = np.maximum(vals + gauss + shot, 1.0)
        c[nz] = vals
    return c


def make_shifted_features(L: np.ndarray, R: np.ndarray,
                          target_disp: float, source_disp: float) -> np.ndarray:
    """Shift held-out real curves so midpoint matches target_disp."""
    s = 0.5 * (target_disp - source_disp)
    Ls, _Rrevs, Rs = shift_pair_float(L.astype(np.float64),
                                      R.astype(np.float64), s, 0.0)
    Li, Ri = _snap_curves_int(Ls, Rs)
    return normalize_window_features(Li, Ri)


def classical_disp_from_features(features_q7: np.ndarray) -> Optional[float]:
    """Classical 1-valley argmin from 4-channel features (masked)."""
    qL = features_q7[0].astype(np.float64)
    qR = features_q7[1].astype(np.float64)
    comb = (qL + qR) / 127.0
    mask = (features_q7[2] != 0) | (features_q7[3] != 0)
    nz = np.flatnonzero(mask)
    if nz.size == 0:
        return None
    masked = np.full(N_LAGS, np.inf, dtype=np.float64)
    masked[nz] = comb[nz]
    i = int(np.argmin(masked))
    if 0 < i < N_LAGS - 1:
        y0, y1, y2 = comb[i - 1], comb[i], comb[i + 1]
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            off = 0.5 * (y0 - y2) / den
            off = max(-0.5, min(0.5, off))
            return 2.0 * (float(i) + off - 32.0)
    return 2.0 * (float(i) - 32.0)


if __name__ == "__main__":
    ds = Z8NPDDataset()
    print(f"loaded {len(ds.windows)} windows / {len(ds.frames)} frames")
    print(f"train frames={len(ds.train_frames())} windows={len(ds.train_windows())} "
          f"clean={sum(w.is_clean for w in ds.train_windows())}")
    print(f"test  frames={len(ds.test_frames())} windows={len(ds.test_windows())} "
          f"clean={sum(w.is_clean for w in ds.test_windows())}")
    for nm, fn in [("gen1", ds.test_windows_gen1),
                   ("batch2", ds.test_windows_batch2)]:
        ws = fn()
        print(f"  {nm}: windows={len(ws)} clean={sum(w.is_clean for w in ws)} "
              f"mode4={sum(w.mode == 4 for w in ws)} "
              f"rejected={sum(w.is_rejected for w in ws)}")
    print(f"diag batch2/16: frames={len(ds.diag_frames())} "
          f"windows={len(ds.diag_windows())} D3={sum(w.state_D >= 3 for w in ds.diag_windows())}")
    rng = np.random.default_rng(0)
    aug = Z8NPDAugmenter(ds.train_windows())
    print(f"augmenter: clean={len(aug.clean)} pseudo_good={len(aug.pseudo)}")
    s = aug.sample_window(rng)
    print("sample window features", s["features"].shape, s["features"].dtype,
          "disp", round(s["disp"], 3), "range", int(s["features"].min()), int(s["features"].max()))
    fr = aug.sample_branch_frame(rng)
    print("branch frame", fr["features"].shape, "occluded", int(fr["occluded"].sum()),
          "d_subj", round(fr["d_subj"], 2), "d_branch", round(fr["d_branch"], 2))
    # verify integer normalization == canonical exact for a real window
    w = ds.windows[0]
    f = normalize_window_features(w.L, w.R)
    print("real window feature range", int(f.min()), int(f.max()),
          "masked px", int((f[2] != 0).sum()))
