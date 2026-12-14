#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SimCC 48x32 eye head: soft targets, losses, and pure-integer decoding.

The BIRD_REFINE v2 graph emits 82 Q12 values:

    out[0]        bird logit
    out[1]        eye-visibility logit
    out[2:50]     x logits, 48 bins (2.0 px/bin over 96 px)
    out[50:82]    y logits, 32 bins (2.0 px/bin over 64 px)

Bin centre ``i`` maps to ``(i + 0.5) / bins``.  The decoder is a 3-tap
parabolic interpolation around the argmax.  ``decode_int_q16`` uses only
integer arithmetic on int32 Q12 logits; it is the reference that the C /
Stage-2 decoder must mirror bit-for-bit.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

BINS_X = 48
BINS_Y = 32
SIGMA_BINS = 1.5
OUT_DIM = 2 + BINS_X + BINS_Y
X_SLICE = slice(2, 2 + BINS_X)
Y_SLICE = slice(2 + BINS_X, 2 + BINS_X + BINS_Y)


# ---------------------------------------------------------------------------
# Training targets / losses
# ---------------------------------------------------------------------------


def gaussian_targets(
    coordinates: torch.Tensor,
    bins: int,
    *,
    sigma: float = SIGMA_BINS,
) -> torch.Tensor:
    """Normalised coordinate -> normalised 1-D Gaussian soft target."""
    centres = coordinates * float(bins) - 0.5
    index = torch.arange(bins, device=coordinates.device, dtype=coordinates.dtype)
    distance = index.reshape(1, -1) - centres.reshape(-1, 1)
    target = torch.exp(-0.5 * (distance / float(sigma)) ** 2)
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return target


def simcc_ce(
    x_logits: torch.Tensor,
    y_logits: torch.Tensor,
    coordinates: torch.Tensor,
    mask: torch.Tensor,
    *,
    sigma: float = SIGMA_BINS,
) -> torch.Tensor:
    """Masked Gaussian soft-target cross-entropy over x and y bins."""
    target_x = gaussian_targets(coordinates[:, 0], BINS_X, sigma=sigma)
    target_y = gaussian_targets(coordinates[:, 1], BINS_Y, sigma=sigma)
    loss_x = -(target_x * F.log_softmax(x_logits, dim=1)).sum(dim=1)
    loss_y = -(target_y * F.log_softmax(y_logits, dim=1)).sum(dim=1)
    return ((loss_x + loss_y) * mask).sum() / mask.sum().clamp_min(1.0)


def simcc_expectation(
    x_logits: torch.Tensor, y_logits: torch.Tensor
) -> torch.Tensor:
    """Differentiable softmax-expectation eye coordinate (for aux Smooth-L1)."""
    x_centres = (
        torch.arange(BINS_X, device=x_logits.device, dtype=x_logits.dtype) + 0.5
    ) / BINS_X
    y_centres = (
        torch.arange(BINS_Y, device=y_logits.device, dtype=y_logits.dtype) + 0.5
    ) / BINS_Y
    x = (F.softmax(x_logits, dim=1) * x_centres.reshape(1, -1)).sum(dim=1)
    y = (F.softmax(y_logits, dim=1) * y_centres.reshape(1, -1)).sum(dim=1)
    return torch.stack([x, y], dim=1)


# ---------------------------------------------------------------------------
# Floating-point decode (FP32 reference / preview)
# ---------------------------------------------------------------------------


def _parabolic_delta(previous: float, peak: float, following: float) -> float:
    denominator = previous - 2.0 * peak + following
    if denominator >= 0.0:
        return 0.0
    delta = (previous - following) / (2.0 * denominator)
    return float(min(0.5, max(-0.5, delta)))


def decode_float(
    x_logits: np.ndarray, y_logits: np.ndarray
) -> np.ndarray:
    """Float decode for FP32 logits; returns normalised [N, 2] coordinates."""
    x_logits = np.asarray(x_logits, dtype=np.float64)
    y_logits = np.asarray(y_logits, dtype=np.float64)
    if x_logits.ndim == 1:
        x_logits = x_logits[None, :]
    if y_logits.ndim == 1:
        y_logits = y_logits[None, :]
    out = np.empty((x_logits.shape[0], 2), dtype=np.float64)
    for row in range(x_logits.shape[0]):
        ix = int(np.argmax(x_logits[row]))
        if 0 < ix < BINS_X - 1:
            delta_x = _parabolic_delta(
                float(x_logits[row, ix - 1]),
                float(x_logits[row, ix]),
                float(x_logits[row, ix + 1]),
            )
        else:
            delta_x = 0.0
        iy = int(np.argmax(y_logits[row]))
        if 0 < iy < BINS_Y - 1:
            delta_y = _parabolic_delta(
                float(y_logits[row, iy - 1]),
                float(y_logits[row, iy]),
                float(y_logits[row, iy + 1]),
            )
        else:
            delta_y = 0.0
        out[row, 0] = (ix + 0.5 + delta_x) / BINS_X
        out[row, 1] = (iy + 0.5 + delta_y) / BINS_Y
    return out


# ---------------------------------------------------------------------------
# Pure-integer decode (Host C Q12 logits)
# ---------------------------------------------------------------------------


def _round_div_signed(numerator: int, denominator: int) -> int:
    """Integer division with round-half-away-from-zero."""
    if denominator == 0:
        return 0
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    if numerator >= 0:
        return (numerator + denominator // 2) // denominator
    return -((-numerator + denominator // 2) // denominator)


def _delta_q16(values: Sequence[int], index: int) -> int:
    if index <= 0 or index >= len(values) - 1:
        return 0
    previous = int(values[index - 1])
    peak = int(values[index])
    following = int(values[index + 1])
    denominator = previous - 2 * peak + following
    if denominator >= 0:
        return 0
    numerator = previous - following
    # delta = numerator / (2*denominator); Q16 integer rounding.
    delta = _round_div_signed(numerator * 65536, 2 * denominator)
    return max(-32768, min(32768, delta))


def _bin_centre_q16(index: int, bins: int) -> int:
    # ((index + 0.5) / bins) * 65536 = ((2*index + 1) * 32768) / bins
    return _round_div_signed((2 * index + 1) * 32768, bins)


def decode_int_q16(
    x_logits: np.ndarray, y_logits: np.ndarray
) -> np.ndarray:
    """Pure-integer decode of Q12 logits; returns normalised Q16 [N, 2]."""
    x_logits = np.asarray(x_logits)
    y_logits = np.asarray(y_logits)
    if x_logits.ndim == 1:
        x_logits = x_logits[None, :]
    if y_logits.ndim == 1:
        y_logits = y_logits[None, :]
    if x_logits.shape[1] != BINS_X or y_logits.shape[1] != BINS_Y:
        raise ValueError("SimCC logits must be [N,48] and [N,32]")
    out = np.empty((x_logits.shape[0], 2), dtype=np.int64)
    for row in range(x_logits.shape[0]):
        ix = int(np.argmax(x_logits[row]))
        iy = int(np.argmax(y_logits[row]))
        x_q16 = _bin_centre_q16(ix, BINS_X) + _round_div_signed(_delta_q16(x_logits[row], ix), BINS_X)
        y_q16 = _bin_centre_q16(iy, BINS_Y) + _round_div_signed(_delta_q16(y_logits[row], iy), BINS_Y)
        out[row, 0] = x_q16
        out[row, 1] = y_q16
    return out


def q16_to_float(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) / 65536.0


def decode_int(
    x_logits_q12: np.ndarray, y_logits_q12: np.ndarray
) -> np.ndarray:
    """Convenience float conversion of the pure-integer decoder."""
    return q16_to_float(decode_int_q16(x_logits_q12, y_logits_q12))


# ---------------------------------------------------------------------------
# Self-check: integer vs float decode
# ---------------------------------------------------------------------------


def decode_parity_report(
    x_logits_q12: np.ndarray,
    y_logits_q12: np.ndarray,
    *,
    width: int = 96,
    height: int = 64,
) -> dict:
    integer = decode_int_q16(x_logits_q12, y_logits_q12)
    floating = decode_float(
        np.asarray(x_logits_q12, dtype=np.float64),
        np.asarray(y_logits_q12, dtype=np.float64),
    )
    diff_px = np.linalg.norm(
        (q16_to_float(integer) - floating) * np.asarray([width, height]),
        axis=1,
    )
    return {
        "samples": int(diff_px.size),
        "max_px": float(np.max(diff_px)) if diff_px.size else 0.0,
        "mean_px": float(np.mean(diff_px)) if diff_px.size else 0.0,
        "passed": bool(diff_px.size == 0 or float(np.max(diff_px)) <= 0.01),
    }


__all__ = [
    "BINS_X",
    "BINS_Y",
    "OUT_DIM",
    "SIGMA_BINS",
    "X_SLICE",
    "Y_SLICE",
    "decode_float",
    "decode_int",
    "decode_int_q16",
    "decode_parity_report",
    "gaussian_targets",
    "q16_to_float",
    "simcc_ce",
    "simcc_expectation",
]
