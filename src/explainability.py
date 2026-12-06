"""SHAP-based explanations for individual predictions.

Explanations answer "which inputs moved this score, and by how much". They are
decision support, not evidence: a high SHAP value means the model found an
unusual pattern, never that fraud occurred.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .feature_engineering import FEATURE_DESCRIPTIONS

# Templates that turn a raw feature contribution into a readable sentence.
_REASON_TEMPLATES: dict[str, str] = {
    "error_balance_orig": (
        "The origin account balance does not reconcile with the amount "
        "(unexplained difference of {value:,.2f})."
    ),
    "error_balance_dest": (
        "The destination balance does not reconcile with the credited amount "
        "(unexplained difference of {value:,.2f})."
    ),
    "abs_error_balance_orig": (
        "There is a large unexplained change in the origin account balance "
        "({value:,.2f})."
    ),
    "orig_balance_zeroed": (
        "The transaction emptied the origin account, a pattern common in "
        "account-drain fraud."
    ),
    "dest_balance_unchanged": (
        "The destination account was not credited despite the transfer."
    ),
    "amount_to_orig_balance": (
        "The amount is {value:.1f}x the origin account's opening balance."
    ),
    "amount_to_dest_balance": (
        "The amount is {value:.1f}x the destination account's opening balance."
    ),
    "amount_vs_type_median": (
        "The amount is {value:.1f}x the typical amount for this transaction type."
    ),
    "amount_log": "The transaction amount is unusually large ({value:,.2f}).",
    "is_transfer_or_cashout": (
        "This is a TRANSFER/CASH_OUT money-movement transaction, where fraud "
        "concentrates in this dataset."
    ),
    "is_large_amount": "The amount exceeds the 200,000 large-value threshold.",
    "dest_balance_before": (
        "The destination account balance before the transaction is unusual "
        "({value:,.2f})."
    ),
    "orig_balance_before": (
        "The origin account balance before the transaction is unusual "
        "({value:,.2f})."
    ),
    "step_hour": "The transaction occurred at an unusual hour ({value:.0f}:00).",
    "step_day": "The position of this transaction within the simulation is unusual.",
}

_TYPE_LABELS = {
    "type_CASH_IN": "CASH_IN",
    "type_CASH_OUT": "CASH_OUT",
    "type_DEBIT": "DEBIT",
    "type_PAYMENT": "PAYMENT",
    "type_TRANSFER": "TRANSFER",
    "type_UNKNOWN": "unknown",
}


class ExplanationService:
    """Wraps a fitted estimator with the appropriate SHAP explainer."""

    def __init__(
        self,
        estimator: Any,
        feature_names: list[str],
        background: np.ndarray | None = None,
    ) -> None:
        self.estimator = estimator
        self.feature_names = list(feature_names)
        self.background = background
        self._explainer: Any = None
        self._explainer_error: str | None = None

    # ------------------------------------------------------------------ #
    # Explainer construction
    # ------------------------------------------------------------------ #
    def _build_explainer(self) -> Any:
        if self._explainer is not None or self._explainer_error is not None:
            return self._explainer

        import shap

        model = self.estimator
        try:
            self._explainer = shap.TreeExplainer(model)
            return self._explainer
        except Exception:  # not a tree model (or unsupported booster)
            pass

        try:
            masker = self.background
            if masker is None:
                masker = np.zeros((1, len(self.feature_names)))
            self._explainer = shap.LinearExplainer(model, masker)
            return self._explainer
        except Exception:
            pass

        try:
            background = self.background
            if background is None:
                background = np.zeros((10, len(self.feature_names)))
            self._explainer = shap.KernelExplainer(model.predict_proba, background)
            return self._explainer
        except Exception as exc:  # pragma: no cover - environment dependent
            self._explainer_error = f"SHAP explainer unavailable: {exc}"
            return None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def explain(
        self,
        matrix: np.ndarray,
        *,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Return the top-k signed contributions for a single row."""
        results = self.explain_batch(matrix, top_k=top_k)
        return results[0] if results else []

    def explain_batch(
        self,
        matrix: np.ndarray,
        *,
        top_k: int = 6,
    ) -> list[list[dict[str, Any]]]:
        """Return top-k contributions for each row of ``matrix``."""
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)

        explainer = self._build_explainer()
        if explainer is None:
            return [[] for _ in range(matrix.shape[0])]

        try:
            values = self._shap_values(explainer, matrix)
        except Exception as exc:  # pragma: no cover - environment dependent
            self._explainer_error = f"SHAP explanation failed: {exc}"
            return [[] for _ in range(matrix.shape[0])]

        payload: list[list[dict[str, Any]]] = []
        for row_index in range(matrix.shape[0]):
            row_values = matrix[row_index]
            contributions = values[row_index]
            order = np.argsort(-np.abs(contributions))[:top_k]
            items: list[dict[str, Any]] = []
            for feature_index in order:
                name = self.feature_names[feature_index]
                contribution = float(contributions[feature_index])
                items.append(
                    {
                        "feature": name,
                        "label": FEATURE_DESCRIPTIONS.get(name, name),
                        "value": _safe_float(row_values[feature_index]),
                        "contribution": round(contribution, 5),
                        "direction": "increases_risk" if contribution > 0 else "decreases_risk",
                    }
                )
            payload.append(items)
        return payload

    def _shap_values(self, explainer: Any, matrix: np.ndarray) -> np.ndarray:
        raw = explainer.shap_values(matrix)
        # Normalise the many possible SHAP output shapes to (rows, features).
        if isinstance(raw, list):
            raw = raw[1] if len(raw) > 1 else raw[0]
        raw = np.asarray(raw, dtype=float)
        if raw.ndim == 3:
            # (rows, features, classes) -> positive class
            raw = raw[:, :, -1]
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        return raw

    def mean_abs_importance(
        self,
        matrix: np.ndarray,
        *,
        max_rows: int = 300,
    ) -> list[dict[str, Any]]:
        """Global feature importance as mean |SHAP| over a sample of rows."""
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape[0] > max_rows:
            matrix = matrix[:max_rows]

        explainer = self._build_explainer()
        if explainer is None:
            return []

        try:
            values = self._shap_values(explainer, matrix)
        except Exception:  # pragma: no cover
            return []

        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(-mean_abs)
        return [
            {
                "feature": self.feature_names[i],
                "label": FEATURE_DESCRIPTIONS.get(self.feature_names[i], self.feature_names[i]),
                "importance": round(float(mean_abs[i]), 5),
            }
            for i in order
        ]

    @property
    def error(self) -> str | None:
        return self._explainer_error


def format_reasons(
    explanation: list[dict[str, Any]],
    *,
    max_reasons: int = 4,
) -> list[str]:
    """Turn top SHAP contributions into human-readable fraud indicators."""
    reasons: list[str] = []
    for item in explanation:
        if item["contribution"] <= 0:
            continue  # only risk-increasing drivers are presented as reasons
        feature = item["feature"]
        value = item.get("value", 0.0)

        if feature in _TYPE_LABELS:
            if value and value >= 0.5:
                reasons.append(
                    f"The transaction type is {_TYPE_LABELS[feature]}, a high-risk category in this dataset."
                )
            continue

        template = _REASON_TEMPLATES.get(feature)
        if template:
            try:
                reasons.append(template.format(value=value))
            except (ValueError, TypeError):
                reasons.append(f"{FEATURE_DESCRIPTIONS.get(feature, feature)}.")
        else:
            reasons.append(f"{FEATURE_DESCRIPTIONS.get(feature, feature)} increased the risk score.")

        if len(reasons) >= max_reasons:
            break

    if not reasons:
        reasons.append(
            "No single feature increased risk materially; the score reflects the model's "
            "overall reading of this transaction."
        )
    return reasons[:max_reasons]


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return round(number, 5)
