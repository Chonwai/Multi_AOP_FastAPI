"""Binary metrics, calibration bins, and fold uncertainty helpers."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calibration_bins(y_true, probs, n_bins=10):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    bins = []
    ece = 0.0
    for index in range(n_bins):
        lo, hi = index / n_bins, (index + 1) / n_bins
        if index == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        mean_pred = float(probs[mask].mean()) if count else 0.0
        frac_pos = float(y_true[mask].mean()) if count else 0.0
        if count:
            ece += (count / len(y_true)) * abs(frac_pos - mean_pred)
        bins.append(
            {
                "bin": index,
                "lo": lo,
                "hi": hi,
                "count": count,
                "mean_pred": mean_pred,
                "frac_pos": frac_pos,
            }
        )
    return ece, bins


def binary_metrics(y_true, probs, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    ece, bins = calibration_bins(y_true, probs)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "ece": float(ece),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "threshold": threshold,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "calibration": bins,
    }


def summarize(values):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    sem = std / np.sqrt(len(arr)) if len(arr) else 0.0
    # t critical 95% for small n; fall back to normal for large n.
    try:
        from scipy.stats import t

        half = float(t.ppf(0.975, len(arr) - 1) * sem) if len(arr) > 1 else 0.0
    except Exception:
        half = 1.96 * sem
    return {"mean": mean, "std": std, "ci95_low": mean - half, "ci95_high": mean + half}


def recall_at_threshold(probs, threshold=0.5):
    probs = np.asarray(probs, dtype=float)
    if len(probs) == 0:
        return 0.0
    return float((probs >= threshold).mean())
