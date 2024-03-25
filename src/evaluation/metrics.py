"""Classification and lead-time metrics for failure prediction evaluation.

Covers standard binary classification metrics (precision, recall, F1,
AUROC, PR-AUC) and operational metrics specific to predictive maintenance:
how far ahead failures are flagged and the detection rate at various
lead-time thresholds.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute precision, recall, F1, specificity, AUROC, and PR-AUC.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_pred:
        Binary predictions at the operating threshold.
    y_proba:
        Predicted probabilities (required for AUROC/PR-AUC).

    Returns
    -------
    Dictionary of metric name -> value.
    """
    metrics: Dict[str, float] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
    }

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["true_positives"]  = int(tp)
        metrics["false_positives"] = int(fp)
        metrics["true_negatives"]  = int(tn)
        metrics["false_negatives"] = int(fn)
        metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        metrics["miss_rate"]   = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    if y_proba is not None:
        if len(np.unique(y_true)) > 1:
            metrics["auroc"]  = float(roc_auc_score(y_true, y_proba))
            metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
        else:
            logger.warning("Only one class in y_true; AUROC and PR-AUC undefined.")

    return metrics


def compute_lead_time_metrics(
    predictions: pd.DataFrame,
    failure_dates: List[pd.Timestamp],
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Quantify how far in advance the model alerts before actual failures.

    Parameters
    ----------
    predictions:
        DataFrame with columns 'timestamp' (pd.Timestamp) and 'proba'.
    failure_dates:
        List of known failure timestamps.
    threshold:
        Probability threshold for a positive alert.

    Returns
    -------
    Lead-time statistics in days plus detection rate.
    """
    lead_times: List[float] = []

    for fd in failure_dates:
        pre_failure = predictions[
            (predictions["timestamp"] < fd)
            & (predictions["proba"] >= threshold)
        ]
        if len(pre_failure) > 0:
            first_alert = pre_failure["timestamp"].min()
            lead_days = (fd - first_alert).total_seconds() / 86400.0
            lead_times.append(lead_days)

    n_detected = len(lead_times)
    n_total = len(failure_dates)

    if n_detected == 0:
        return {
            "mean_lead_days": 0.0,
            "median_lead_days": 0.0,
            "max_lead_days": 0.0,
            "min_lead_days": 0.0,
            "std_lead_days": 0.0,
            "detected_failures": 0,
            "total_failures": n_total,
            "detection_rate": 0.0,
        }

    return {
        "mean_lead_days":   float(np.mean(lead_times)),
        "median_lead_days": float(np.median(lead_times)),
        "max_lead_days":    float(np.max(lead_times)),
        "min_lead_days":    float(np.min(lead_times)),
        "std_lead_days":    float(np.std(lead_times)),
        "detected_failures": n_detected,
        "total_failures":    n_total,
        "detection_rate":    float(n_detected / n_total),
    }


def detection_rate_by_lead_time(
    timestamps: pd.DatetimeIndex,
    y_proba: np.ndarray,
    failure_dates: List[pd.Timestamp],
    threshold: float = 0.50,
    horizons_days: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Compute detection rate at different lead-time horizons.

    Parameters
    ----------
    horizons_days:
        List of lead-time thresholds in days to evaluate.

    Returns
    -------
    DataFrame with columns: lead_time_days, detection_rate, n_detected.
    """
    horizons = horizons_days or list(range(7, 300, 14))
    rows = []
    for lt in horizons:
        detected = 0
        for fd in failure_dates:
            window_start = fd - pd.Timedelta(days=lt)
            mask = (timestamps >= window_start) & (timestamps <= fd)
            if mask.any() and y_proba[mask].max() >= threshold:
                detected += 1
        rows.append({
            "lead_time_days": lt,
            "detection_rate": detected / max(len(failure_dates), 1),
            "n_detected": detected,
        })
    return pd.DataFrame(rows)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    min_precision: float = 0.90,
) -> Tuple[float, Dict[str, float]]:
    """Find the threshold that maximises recall at a precision floor.

    Falls back to maximum F1 if the precision target is not achievable.

    Returns
    -------
    (threshold, {precision, recall, f1, threshold})
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    valid = precision[:-1] >= min_precision
    if valid.any():
        best = int(np.where(valid)[0][np.argmax(recall[:-1][valid])])
    else:
        logger.warning(
            f"Cannot achieve precision >= {min_precision:.0%}. Using max-F1 threshold."
        )
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
        best = int(np.argmax(f1))

    t = float(thresholds[best])
    p = float(precision[best])
    r = float(recall[best])
    f = 2 * p * r / (p + r + 1e-10)
    return t, {"precision": p, "recall": r, "f1": f, "threshold": t}


def generate_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    model_name: str = "Model",
) -> str:
    """Produce a human-readable evaluation report string."""
    metrics = compute_classification_metrics(y_true, y_pred, y_proba)
    lines = [
        f"Evaluation Report: {model_name}",
        "=" * 50,
    ]
    float_keys = ["precision", "recall", "f1", "specificity", "miss_rate", "auroc", "pr_auc"]
    int_keys = ["true_positives", "false_positives", "true_negatives", "false_negatives"]
    for k in float_keys:
        if k in metrics:
            lines.append(f"  {k:20s}: {metrics[k]:.4f}")
    for k in int_keys:
        if k in metrics:
            lines.append(f"  {k:20s}: {metrics[k]}")
    lines.append("")
    lines.append(
        classification_report(
            y_true, y_pred, target_names=["Normal", "Failure"], zero_division=0
        )
    )
    return "\n".join(lines)
