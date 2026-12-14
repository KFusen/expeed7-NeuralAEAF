"""LAND5 metrics and the horizontal-flip landmark permutation.

The canonical point order is::

    0 L-eye, 1 R-eye, 2 nose, 3 L-mouth, 4 R-mouth

A horizontal flip must map ``x -> 1-x`` and swap ``0<->1`` and ``3<->4``.
The 10-vector index pairs are therefore ``(0,1)<->(2,3)`` and
``(6,7)<->(8,9)``.  ``selftest_flip_swap`` asserts this explicitly.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - metrics stay numpy-only
    torch = None

EYE_PAIR = (0, 1)
MOUTH_PAIR = (3, 4)
FLIP_POINT_PERMUTATION = (1, 0, 2, 4, 3)


def flip_landmarks_np(coords: np.ndarray) -> np.ndarray:
    """Flip normalised 5-point coordinates horizontally (numpy)."""
    coords = np.asarray(coords, dtype=np.float64)
    points = coords.reshape(-1, 5, 2).copy()
    points[..., 0] = 1.0 - points[..., 0]
    return points[:, FLIP_POINT_PERMUTATION, :].reshape(-1, 10)


def flip_landmarks_torch(coords):
    """Flip normalised 5-point coordinates horizontally (torch)."""
    if torch is None:
        raise RuntimeError("torch is required for flip_landmarks_torch")
    points = coords.reshape(-1, 5, 2).clone()
    points[..., 0] = 1.0 - points[..., 0]
    return points[:, FLIP_POINT_PERMUTATION, :].reshape(-1, 10)


def selftest_flip_swap() -> dict:
    """Assert the exact eye/mouth pair swap on synthetic distinct points."""
    points = np.asarray(
        [[[0.10, 0.10], [0.90, 0.20], [0.50, 0.50], [0.20, 0.80], [0.80, 0.90]]],
        dtype=np.float64,
    )
    flat = points.reshape(1, 10)
    flipped = flip_landmarks_np(flat).reshape(5, 2)
    expected = np.asarray(
        [
            [1.0 - 0.90, 0.20],  # new L-eye = old R-eye
            [1.0 - 0.10, 0.10],  # new R-eye = old L-eye
            [1.0 - 0.50, 0.50],  # nose unchanged except x
            [1.0 - 0.80, 0.90],  # new L-mouth = old R-mouth
            [1.0 - 0.20, 0.80],  # new R-mouth = old L-mouth
        ]
    )
    if not np.allclose(flipped, expected, atol=1e-12, rtol=0.0):
        raise AssertionError(f"flip permutation mismatch: {flipped} != {expected}")
    # Explicit 10-vector pair checks requested by the gate.
    if not np.allclose(flipped[0], [1.0 - 0.90, 0.20]):
        raise AssertionError("eye pair 0<->1 not swapped")
    if not np.allclose(flipped[1], [1.0 - 0.10, 0.10]):
        raise AssertionError("eye pair 1<->0 not swapped")
    if not np.allclose(flipped[3], [1.0 - 0.80, 0.90]):
        raise AssertionError("mouth pair 3<->4 not swapped")
    if not np.allclose(flipped[4], [1.0 - 0.20, 0.80]):
        raise AssertionError("mouth pair 4<->3 not swapped")
    result = {
        "passed": True,
        "permutation": list(FLIP_POINT_PERMUTATION),
        "eye_pairs": [[0, 1], [2, 3]],
        "mouth_pairs": [[6, 7], [8, 9]],
        "expected": expected.tolist(),
        "actual": flipped.tolist(),
    }
    if torch is not None:
        torch_flipped = (
            flip_landmarks_torch(torch.from_numpy(flat)).numpy().reshape(5, 2)
        )
        if not np.allclose(torch_flipped, expected, atol=1e-6, rtol=0.0):
            raise AssertionError("torch flip permutation differs from numpy")
        result["torch_matches_numpy"] = True
    return result


def nme_iod(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    width: int = 48,
    height: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample NME normalised by the ground-truth inter-ocular distance."""
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 5, 2)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 5, 2)
    scale = np.asarray([width, height], dtype=np.float64)
    pred_px = predictions * scale
    gt_px = targets * scale
    iod = np.linalg.norm(gt_px[:, 0] - gt_px[:, 1], axis=1)
    point_error = np.linalg.norm(pred_px - gt_px, axis=2)
    nme = point_error.mean(axis=1) / np.maximum(iod, 1.0e-6)
    return nme, point_error, iod


def summarize_land5(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    width: int = 48,
    height: int = 48,
) -> dict:
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 5, 2)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 5, 2)
    nme, point_error, iod = nme_iod(
        predictions, targets, width=width, height=height
    )
    nme_pct = nme * 100.0
    per_point = {
        "left_eye": {
            "median_px": float(np.median(point_error[:, 0])),
            "mean_px": float(np.mean(point_error[:, 0])),
        },
        "right_eye": {
            "median_px": float(np.median(point_error[:, 1])),
            "mean_px": float(np.mean(point_error[:, 1])),
        },
        "nose": {
            "median_px": float(np.median(point_error[:, 2])),
            "mean_px": float(np.mean(point_error[:, 2])),
        },
        "left_mouth": {
            "median_px": float(np.median(point_error[:, 3])),
            "mean_px": float(np.mean(point_error[:, 3])),
        },
        "right_mouth": {
            "median_px": float(np.median(point_error[:, 4])),
            "mean_px": float(np.mean(point_error[:, 4])),
        },
    }
    eyes = point_error[:, [0, 1]]
    return {
        "count": int(nme.size),
        "nme_iod_percent_mean": float(np.mean(nme_pct)),
        "nme_iod_percent_median": float(np.median(nme_pct)),
        "nme_iod_percent_p90": float(np.percentile(nme_pct, 90)),
        "nme_iod_percent_p95": float(np.percentile(nme_pct, 95)),
        "failure_rate_10_percent": float(np.mean(nme > 0.10)),
        "failure_rate_8_percent": float(np.mean(nme > 0.08)),
        "pixel_error_median": float(np.median(point_error)),
        "pixel_error_mean": float(np.mean(point_error)),
        "eye_median_px": float(np.median(eyes)),
        "eye_mean_px": float(np.mean(eyes)),
        "per_point": per_point,
        "iod_px_min": float(np.min(iod)),
        "iod_px_median": float(np.median(iod)),
        "iod_px_mean": float(np.mean(iod)),
        "width": int(width),
        "height": int(height),
    }


def quantisation_report(
    fp32_outputs: np.ndarray,
    int8_outputs_q12: np.ndarray,
    targets: np.ndarray,
    *,
    width: int = 48,
    height: int = 48,
    q12_scale: float = 4096.0,
) -> dict:
    fp32 = np.asarray(fp32_outputs, dtype=np.float64).reshape(-1, 10)
    int8_float = np.asarray(int8_outputs_q12, dtype=np.float64).reshape(-1, 10) / float(
        q12_scale
    )
    diff = np.abs(fp32 - int8_float)
    scale = np.asarray([width, height] * 5, dtype=np.float64)
    pixel_diff = diff * scale
    per_dim_mae = diff.mean(axis=0)
    per_dim_max = diff.max(axis=0)
    # Per-point Euclidean pixel error between the two outputs.
    point_delta = np.linalg.norm(
        (int8_float.reshape(-1, 5, 2) - fp32.reshape(-1, 5, 2))
        * np.asarray([width, height]),
        axis=2,
    )
    return {
        "q12_scale": float(q12_scale),
        "overall_mae": float(np.mean(diff)),
        "overall_max_abs": float(np.max(diff)),
        "per_dim_mae": [float(value) for value in per_dim_mae],
        "per_dim_max_abs": [float(value) for value in per_dim_max],
        "pixel_mae": float(np.mean(pixel_diff)),
        "pixel_max_abs": float(np.max(pixel_diff)),
        "point_pixel_mae": float(np.mean(point_delta)),
        "point_pixel_max": float(np.max(point_delta)),
        "left_eye_px_mae": float(np.mean(point_delta[:, 0])),
        "right_eye_px_mae": float(np.mean(point_delta[:, 1])),
        "nose_px_mae": float(np.mean(point_delta[:, 2])),
        "mouth_px_mae": float(np.mean(point_delta[:, 3:5])),
    }
