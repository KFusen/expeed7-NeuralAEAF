"""Deterministic metrics for BIRD_REFINE (classification + eye localisation)."""

from __future__ import annotations

import numpy as np


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    positive = values >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUROC with average ranks for tied scores."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    n = int(scores.size)
    n_pos = int(labels.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < n:
        end = start
        while end + 1 < n and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        ranks[order[start : end + 1]] = 0.5 * (start + 1 + end + 1)
        start = end + 1
    return float(
        (ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def binary_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> dict:
    labels = np.asarray(labels, dtype=bool)
    predictions = np.asarray(scores, dtype=np.float64) >= float(threshold)
    tp = int(np.sum(predictions & labels))
    fp = int(np.sum(predictions & ~labels))
    tn = int(np.sum(~predictions & ~labels))
    fn = int(np.sum(~predictions & labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def fpr_at_recall(
    labels: np.ndarray, scores: np.ndarray, target_recall: float = 0.95
) -> dict:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    # Ascending order: the (1 - target_recall) quantile is the threshold at
    # which exactly the top `target_recall` fraction of positives pass.
    positives = np.sort(scores[labels])
    negatives = scores[~labels]
    if positives.size == 0 or negatives.size == 0:
        return {
            "threshold": float("nan"),
            "target_recall": float(target_recall),
            "recall": float("nan"),
            "fpr": float("nan"),
            "hard_negative_reject_rate": float("nan"),
        }
    index = int(np.floor((1.0 - float(target_recall)) * positives.size))
    index = max(0, min(index, positives.size - 1))
    threshold = float(positives[index])
    recall = float(np.mean(positives >= threshold))
    fpr = float(np.mean(negatives >= threshold))
    return {
        "threshold": threshold,
        "target_recall": float(target_recall),
        "recall": recall,
        "fpr": fpr,
        "hard_negative_reject_rate": 1.0 - fpr,
    }


def eye_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    *,
    width: int = 96,
    height: int = 64,
) -> dict:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    count = int(mask.sum())
    if count == 0:
        return {
            "count": 0,
            "median_px": float("nan"),
            "mean_px": float("nan"),
            "hit_3px": float("nan"),
            "hit_5px": float("nan"),
        }
    errors = np.linalg.norm(
        (predictions[mask] - targets[mask]) * np.asarray([width, height]),
        axis=1,
    )
    return {
        "count": count,
        "median_px": float(np.median(errors)),
        "mean_px": float(np.mean(errors)),
        "hit_3px": float(np.mean(errors <= 3.0)),
        "hit_5px": float(np.mean(errors <= 5.0)),
    }


def predictions_from_outputs(
    outputs: np.ndarray, *, output_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert FP32 or Q12 outputs to probabilities / clamped coordinates."""
    outputs = np.asarray(outputs, dtype=np.float64)
    scale = float(output_scale)
    if scale <= 0:
        raise ValueError(f"output_scale must be positive, got {scale}")
    p_bird = sigmoid(outputs[:, 0] / scale)
    p_visible = sigmoid(outputs[:, 1] / scale)
    coordinates = np.clip(outputs[:, 2:4] / scale, 0.0, 1.0)
    return p_bird, p_visible, coordinates


def summarize_outputs(
    outputs: np.ndarray,
    targets: np.ndarray,
    *,
    output_scale: float = 1.0,
    width: int = 96,
    height: int = 64,
) -> dict:
    outputs = np.asarray(outputs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    p_bird, _p_visible, coordinates = predictions_from_outputs(
        outputs, output_scale=output_scale
    )
    return summarize(
        targets[:, 0],
        p_bird,
        targets[:, 1],
        coordinates,
        targets[:, 2:4],
        width=width,
        height=height,
    )


def summarize(
    labels: np.ndarray,
    p_bird: np.ndarray,
    eye_visible: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    width: int = 96,
    height: int = 64,
) -> dict:
    labels = np.asarray(labels, dtype=np.float64)
    p_bird = np.asarray(p_bird, dtype=np.float64)
    eye_visible = np.asarray(eye_visible, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    positive = labels > 0.5
    eye_mask = positive & (eye_visible > 0.5)
    result = {
        "count": int(labels.size),
        "positives": int(positive.sum()),
        "negatives": int((~positive).sum()),
        "auroc": auroc(labels, p_bird),
        "at_0_5": binary_metrics(labels, p_bird, 0.5),
        "at_95_recall": fpr_at_recall(labels, p_bird, 0.95),
        "eye": eye_metrics(
            predictions, targets, eye_mask, width=width, height=height
        ),
    }
    return result
