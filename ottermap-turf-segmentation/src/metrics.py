"""
metrics.py
----------
Segmentation evaluation metrics for the turf detection task.

All functions accept numpy arrays or PyTorch tensors and work
for both binary (single-class) and multi-class segmentation.

Primary metrics used in evaluation:
  - IoU (Intersection over Union) — primary benchmark metric
  - Dice coefficient — F1 in segmentation literature
  - Pixel accuracy
  - Precision / Recall per class
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Core binary metrics (fast numpy implementations)
# ---------------------------------------------------------------------------

def binary_iou(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """
    Binary IoU (Jaccard Index) for turf class.

    Parameters
    ----------
    pred   : (H, W) uint8 predicted binary mask (0/1)
    target : (H, W) uint8 ground-truth binary mask (0/1)
    smooth : Laplace smoothing to avoid division by zero

    Returns
    -------
    float in [0, 1]
    """
    pred = pred.astype(bool).ravel()
    target = target.astype(bool).ravel()
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    return float((intersection + smooth) / (union + smooth))


def binary_dice(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Dice coefficient (F1 score) for the positive class."""
    pred = pred.astype(bool).ravel()
    target = target.astype(bool).ravel()
    intersection = (pred & target).sum()
    return float((2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth))


def binary_precision_recall(
    pred: np.ndarray,
    target: np.ndarray,
    smooth: float = 1e-6,
) -> tuple[float, float]:
    """Precision and Recall for the positive (turf) class."""
    pred = pred.astype(bool).ravel()
    target = target.astype(bool).ravel()
    tp = (pred & target).sum()
    fp = (pred & ~target).sum()
    fn = (~pred & target).sum()
    precision = float((tp + smooth) / (tp + fp + smooth))
    recall = float((tp + smooth) / (tp + fn + smooth))
    return precision, recall


def pixel_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Fraction of correctly classified pixels (all classes)."""
    return float((pred == target).mean())


# ---------------------------------------------------------------------------
# Multi-class metrics (used for logging during training)
# ---------------------------------------------------------------------------

class SegmentationMetrics:
    """
    Accumulates predictions over a full epoch and computes final metrics.

    Usage:
        metrics = SegmentationMetrics(num_classes=2)
        for batch in dataloader:
            ...
            pred_masks = ...   # (B, H, W) int64
            true_masks = ...   # (B, H, W) int64
            metrics.update(pred_masks, true_masks)
        results = metrics.compute()
    """

    def __init__(self, num_classes: int = 2, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """
        Add a batch of predictions to the running confusion matrix.

        Parameters
        ----------
        pred   : (B, H, W) or (H, W) int64 predicted class indices
        target : (B, H, W) or (H, W) int64 ground-truth class indices
        """
        pred = np.asarray(pred).ravel()
        target = np.asarray(target).ravel()

        # Filter ignore_index
        valid = target != self.ignore_index
        pred = pred[valid]
        target = target[valid]

        # Clip to valid range
        pred = np.clip(pred, 0, self.num_classes - 1)
        target = np.clip(target, 0, self.num_classes - 1)

        indices = self.num_classes * target + pred
        cm = np.bincount(indices, minlength=self.num_classes ** 2)
        self.confusion_matrix += cm.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:
        """
        Compute per-class and mean metrics from the accumulated confusion matrix.

        Returns
        -------
        dict with keys: iou_per_class, mean_iou, dice_per_class, mean_dice,
                        pixel_acc, precision_per_class, recall_per_class,
                        f1_per_class, turf_iou, turf_dice, turf_f1
        """
        cm = self.confusion_matrix.astype(np.float64)
        smooth = 1e-6

        # Per-class IoU
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        iou = (tp + smooth) / (tp + fp + fn + smooth)

        # Per-class Dice
        dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)

        # Precision / Recall
        precision = (tp + smooth) / (tp + fp + smooth)
        recall = (tp + smooth) / (tp + fn + smooth)
        f1 = 2 * precision * recall / (precision + recall + smooth)

        # Pixel accuracy
        pix_acc = tp.sum() / (cm.sum() + smooth)

        results = {
            "iou_per_class": iou.tolist(),
            "mean_iou": float(np.mean(iou)),
            "dice_per_class": dice.tolist(),
            "mean_dice": float(np.mean(dice)),
            "pixel_accuracy": float(pix_acc),
            "precision_per_class": precision.tolist(),
            "recall_per_class": recall.tolist(),
            "f1_per_class": f1.tolist(),
            # Turf-specific (class index 1)
            "turf_iou": float(iou[1]) if len(iou) > 1 else float(iou[0]),
            "turf_dice": float(dice[1]) if len(dice) > 1 else float(dice[0]),
            "turf_f1": float(f1[1]) if len(f1) > 1 else float(f1[0]),
            "turf_precision": float(precision[1]) if len(precision) > 1 else float(precision[0]),
            "turf_recall": float(recall[1]) if len(recall) > 1 else float(recall[0]),
        }
        return results

    def print_summary(self, results: dict | None = None) -> None:
        """Pretty-print a metrics summary."""
        if results is None:
            results = self.compute()
        print("\n" + "=" * 50)
        print("  SEGMENTATION METRICS SUMMARY")
        print("=" * 50)
        print(f"  Mean IoU       : {results['mean_iou']:.4f}")
        print(f"  Turf IoU       : {results['turf_iou']:.4f}")
        print(f"  Turf Dice      : {results['turf_dice']:.4f}")
        print(f"  Turf F1        : {results['turf_f1']:.4f}")
        print(f"  Turf Precision : {results['turf_precision']:.4f}")
        print(f"  Turf Recall    : {results['turf_recall']:.4f}")
        print(f"  Pixel Accuracy : {results['pixel_accuracy']:.4f}")
        print("=" * 50 + "\n")
