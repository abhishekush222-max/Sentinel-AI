"""Probability calibration helpers.

SMOTE and ``scale_pos_weight`` both distort predicted probabilities: a model
trained on an artificially balanced sample outputs probabilities centred near
0.5 rather than the true base rate. Calibrating on the untouched validation
split restores probabilities that mean what they say, which the risk score
depends on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


@dataclass
class ProbabilityCalibrator:
    """Monotone probability calibration fitted on held-out data.

    Uses isotonic regression when there are enough positive examples, and falls
    back to Platt scaling (a one-dimensional logistic fit) otherwise.
    """

    min_positives_for_isotonic: int = 50
    method_: str = field(default="identity", init=False)
    model_: object | None = field(default=None, init=False)
    brier_before_: float | None = field(default=None, init=False)
    brier_after_: float | None = field(default=None, init=False)
    fitted_: bool = field(default=False, init=False)

    def fit(self, probabilities: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        probabilities = np.asarray(probabilities, dtype=float).ravel()
        y_true = np.asarray(y_true, dtype=int).ravel()
        if probabilities.size != y_true.size:
            raise ValueError("probabilities and y_true must have the same length")

        positives = int(y_true.sum())
        self.brier_before_ = float(brier_score_loss(y_true, probabilities))

        if probabilities.size == 0:
            return self

        if positives >= self.min_positives_for_isotonic and positives < len(y_true):
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.model_.fit(probabilities, y_true)
            self.method_ = "isotonic"
        elif positives >= 2 and positives < len(y_true):
            # Platt scaling: logistic regression on the logit of the probability.
            logits = _logit(probabilities).reshape(-1, 1)
            self.model_ = LogisticRegression(solver="lbfgs")
            self.model_.fit(logits, y_true)
            self.method_ = "platt"
        else:
            self.method_ = "identity"

        self.fitted_ = True
        calibrated = self.transform(probabilities)
        self.brier_after_ = float(brier_score_loss(y_true, calibrated))
        return self

    def transform(self, probabilities: np.ndarray) -> np.ndarray:
        probabilities = np.clip(np.asarray(probabilities, dtype=float).ravel(), 0.0, 1.0)
        if self.method_ == "isotonic" and self.model_ is not None:
            return np.clip(self.model_.predict(probabilities), 0.0, 1.0)
        if self.method_ == "platt" and self.model_ is not None:
            logits = _logit(probabilities).reshape(-1, 1)
            return np.clip(self.model_.predict_proba(logits)[:, 1], 0.0, 1.0)
        return probabilities

    @property
    def is_fitted(self) -> bool:
        return self.fitted_

    def summary(self) -> dict[str, object]:
        return {
            "method": self.method_,
            "brier_before": None if self.brier_before_ is None else round(self.brier_before_, 6),
            "brier_after": None if self.brier_after_ is None else round(self.brier_after_, 6),
        }


def _logit(probabilities: np.ndarray) -> np.ndarray:
    eps = 1e-6
    clipped = np.clip(probabilities, eps, 1 - eps)
    return np.log(clipped / (1 - clipped))
