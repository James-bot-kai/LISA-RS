"""Shared binary-segmentation metrics for training, evaluation, and inference.

SAM's mask decoder returns logits. A probability threshold of 0.5 therefore
corresponds to a logit threshold of 0.0. Keeping this conversion here prevents
the training and standalone inference paths from silently using different
decision boundaries.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


COUNT_KEYS = ("tp", "fp", "fn", "tn")


def mask_from_logits(logits, threshold: float = 0.0) -> np.ndarray:
    """Convert SAM mask logits to a boolean mask."""

    return np.asarray(logits) > threshold


def confusion_counts(prediction, target, valid_mask=None) -> dict[str, int]:
    """Return TP/FP/FN/TN counts for two equally shaped binary masks."""

    pred = np.asarray(prediction, dtype=bool)
    gt = np.asarray(target, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"prediction and target shapes differ: {pred.shape} != {gt.shape}")

    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != gt.shape:
            raise ValueError(f"valid_mask and target shapes differ: {valid.shape} != {gt.shape}")
        pred = pred[valid]
        gt = gt[valid]

    return {
        "tp": int(np.logical_and(pred, gt).sum()),
        "fp": int(np.logical_and(pred, np.logical_not(gt)).sum()),
        "fn": int(np.logical_and(np.logical_not(pred), gt).sum()),
        "tn": int(np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum()),
    }


def metrics_from_counts(counts: Mapping[str, int]) -> dict[str, float | int]:
    """Compute segmentation metrics without dropping valid zero-IoU cases."""

    tp, fp, fn, tn = (int(counts.get(key, 0)) for key in COUNT_KEYS)
    union = tp + fp + fn
    precision_den = tp + fp
    recall_den = tp + fn
    total = tp + fp + fn + tn

    iou = tp / union if union else 0.0
    precision = tp / precision_den if precision_den else 0.0
    recall = tp / recall_den if recall_den else 0.0
    f1_den = precision + recall
    f1 = 2.0 * precision * recall / f1_den if f1_den else 0.0
    pixel_accuracy = (tp + tn) / total if total else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pixel_accuracy": float(pixel_accuracy),
    }


def compute_binary_metrics(prediction, target, valid_mask=None) -> dict[str, float | int]:
    """Compute all binary metrics directly from masks."""

    return metrics_from_counts(confusion_counts(prediction, target, valid_mask=valid_mask))


def merge_counts(counts: Iterable[Mapping[str, int]]) -> dict[str, int]:
    """Merge count dictionaries, for example across batches or ranks."""

    merged = {key: 0 for key in COUNT_KEYS}
    for item in counts:
        for key in COUNT_KEYS:
            merged[key] += int(item.get(key, 0))
    return merged


def summarize_classes(
    class_counts: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, dict[str, float | int]], dict[str, float]]:
    """Return per-class metrics and macro means over every observed class."""

    per_class = {
        class_name: metrics_from_counts(counts)
        for class_name, counts in sorted(class_counts.items())
    }
    if not per_class:
        return per_class, {
            "mIoU": 0.0,
            "mAcc": 0.0,
            "mF1": 0.0,
            "mPrecision": 0.0,
            "mRecall": 0.0,
        }

    values = list(per_class.values())
    return per_class, {
        "mIoU": float(np.mean([item["iou"] for item in values])),
        "mAcc": float(np.mean([item["recall"] for item in values])),
        "mF1": float(np.mean([item["f1"] for item in values])),
        "mPrecision": float(np.mean([item["precision"] for item in values])),
        "mRecall": float(np.mean([item["recall"] for item in values])),
    }
