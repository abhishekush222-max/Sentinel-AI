"""Model evaluation utilities.

Fraud detection is a severe class-imbalance problem: accuracy is close to
useless (predicting "legitimate" for every row scores ~99.8% on PaySim while
catching nothing). Reporting therefore centres on precision, recall, F1,
ROC-AUC and PR-AUC plus the confusion matrix.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Threshold-dependent and threshold-free metrics for one split."""
    y_true = np.asarray(y_true, dtype=int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics: dict[str, float | int] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "support_fraud": int(y_true.sum()),
        "support_total": int(y_true.size),
        "predicted_fraud": int(predictions.sum()),
    }

    # AUCs are undefined when a split contains a single class.
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        metrics["pr_auc"] = float(average_precision_score(y_true, probabilities))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    return metrics


def confusion(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, int]:
    y_true = np.asarray(y_true, dtype=int).ravel()
    predictions = (np.asarray(probabilities, dtype=float).ravel() >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def tune_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    beta: float = 2.0,
    min_precision: float = 0.0,
) -> dict[str, float]:
    """Pick a decision threshold that maximises F-beta on held-out data.

    ``beta=2`` weights recall twice as heavily as precision, reflecting the
    product requirement to prioritise catching fraud while still tracking false
    positives. ``min_precision`` optionally rejects thresholds that admit an
    excessive false-positive rate.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()

    if y_true.sum() == 0:
        return {"threshold": 0.5, "fbeta": 0.0, "precision": 0.0, "recall": 0.0}

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    # precision/recall have one more element than thresholds.
    precision = precision[:-1]
    recall = recall[:-1]
    if thresholds.size == 0:
        return {"threshold": 0.5, "fbeta": 0.0, "precision": 0.0, "recall": 0.0}

    beta_sq = beta**2
    denominator = beta_sq * precision + recall
    fbeta = np.divide(
        (1 + beta_sq) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )

    if min_precision > 0:
        allowed = precision >= min_precision
        if not allowed.any():
            allowed = np.ones_like(precision, dtype=bool)
        fbeta = np.where(allowed, fbeta, -1.0)

    best_index = int(np.argmax(fbeta))
    # Clip: thresholds at 0 flag everything and are not operationally useful.
    chosen = float(np.clip(thresholds[best_index], 0.01, 0.99))
    return {
        "threshold": chosen,
        "fbeta": float(fbeta[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
    }


def curve_payload(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    max_points: int = 120,
) -> dict[str, list[float]]:
    """Down-sampled ROC and PR curves so the dashboard can draw them cheaply."""
    y_true = np.asarray(y_true, dtype=int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()

    if len(np.unique(y_true)) < 2:
        return {"roc": [], "pr": []}

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)

    def _thin(values: np.ndarray, other: np.ndarray) -> list[float]:
        if values.size <= max_points:
            return [round(float(v), 6) for v in values]
        idx = np.linspace(0, values.size - 1, max_points).astype(int)
        return [round(float(values[i]), 6) for i in idx]

    return {
        "roc": [{"fpr": f, "tpr": t} for f, t in zip(_thin(fpr, tpr), _thin(tpr, fpr))],
        "pr": [
            {"recall": r, "precision": p}
            for r, p in zip(_thin(recall, precision), _thin(precision, recall))
        ],
    }


def comparison_row(model_name: str, metrics: dict[str, float | int]) -> dict[str, float | str]:
    """Compact row for the model comparison table."""
    return {
        "model": model_name,
        "accuracy": round(float(metrics["accuracy"]), 4),
        "precision": round(float(metrics["precision"]), 4),
        "recall": round(float(metrics["recall"]), 4),
        "f1": round(float(metrics["f1"]), 4),
        "roc_auc": round(float(metrics["roc_auc"]), 4),
        "pr_auc": round(float(metrics["pr_auc"]), 4),
        "threshold": round(float(metrics["threshold"]), 4),
        "false_positives": int(metrics["false_positives"]),
        "false_negatives": int(metrics["false_negatives"]),
    }
