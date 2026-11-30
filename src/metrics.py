import numpy as np


def binary_segmentation_metrics(y_true, y_prob, threshold=0.5, eps=1e-7):
    gt = np.asarray(y_true) > 0.5
    pred = np.asarray(y_prob) >= threshold
    tp = np.logical_and(gt, pred).sum(dtype=np.float64)
    fp = np.logical_and(~gt, pred).sum(dtype=np.float64)
    fn = np.logical_and(gt, ~pred).sum(dtype=np.float64)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return {"dice": float(dice), "iou": float(iou),
            "precision": float(precision), "recall": float(recall),
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}
