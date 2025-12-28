import numpy as np


def mean_iou_1d(true_low, true_high, pred_low, pred_high, eps: float = 1e-4) -> float:
    true_low = np.asarray(true_low, dtype=float)
    true_high = np.asarray(true_high, dtype=float)
    pred_low = np.asarray(pred_low, dtype=float)
    pred_high = np.asarray(pred_high, dtype=float)

    tl = np.minimum(true_low, true_high) - eps
    th = np.maximum(true_low, true_high) + eps
    pl = np.minimum(pred_low, pred_high) - eps
    ph = np.maximum(pred_low, pred_high) + eps

    inter = np.maximum(0.0, np.minimum(th, ph) - np.maximum(tl, pl))
    union = (th - tl) + (ph - pl) - inter
    return float(np.mean(inter / np.maximum(union, 1e-12)))
