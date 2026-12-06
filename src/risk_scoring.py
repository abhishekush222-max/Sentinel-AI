"""Risk scoring engine.

The supervised model outputs a *calibrated* fraud probability. Raw probabilities
from a rare-event model cluster near zero and are hard to read on a 0-100 scale,
so Sentinel AI converts them into a **risk index**:

    score = 100 * sigmoid( (logit(p) - logit(p_ref)) / temperature )

``p_ref`` is the tuned decision threshold, which means:

* score 50  == the model's decision boundary
* score < 31  low risk, 31-70 medium, 71+ high
* the mapping is strictly monotonic in ``p``, so ranking is preserved

The score is an aid to triage; it is **not** proof that a transaction is
fraudulent. The raw probability is always persisted alongside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .config import (
    DEFAULT_HIGH_SCORE,
    DEFAULT_MEDIUM_SCORE,
    RISK_LOGIT_TEMPERATURE,
    RISK_SCORE_MODE,
)

RISK_LEVELS: tuple[str, ...] = ("Low", "Medium", "High")

_EPS = 1e-6


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _logit(probability: float) -> float:
    p = _clamp(probability, _EPS, 1.0 - _EPS)
    return math.log(p / (1.0 - p))


def _sigmoid(value: float) -> float:
    # Numerically stable sigmoid.
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


@dataclass(frozen=True)
class RiskPolicy:
    """Configurable thresholds that define the risk bands."""

    medium_score: int = DEFAULT_MEDIUM_SCORE
    high_score: int = DEFAULT_HIGH_SCORE
    score_mode: str = RISK_SCORE_MODE
    temperature: float = RISK_LOGIT_TEMPERATURE
    # Length of the review window used for the analytics "high risk" KPI.
    review_window_days: int = 7

    def __post_init__(self) -> None:
        if not 0 < self.medium_score < self.high_score <= 100:
            raise ValueError(
                "Risk thresholds must satisfy 0 < medium_score < high_score <= 100"
            )
        if self.score_mode not in {"calibrated_odds", "probability"}:
            raise ValueError("score_mode must be 'calibrated_odds' or 'probability'")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

    def with_thresholds(self, medium_score: int, high_score: int) -> "RiskPolicy":
        """Return a copy of the policy with different band boundaries."""
        return replace(self, medium_score=medium_score, high_score=high_score)


@dataclass(frozen=True)
class RiskAssessment:
    score: float
    level: str
    probability: float
    calibrated_probability: float
    decision_threshold: float
    is_flagged: bool
    confidence: str

    def as_dict(self) -> dict[str, object]:
        return {
            "risk_score": self.score,
            "risk_level": self.level,
            "probability": self.probability,
            "calibrated_probability": self.calibrated_probability,
            "decision_threshold": self.decision_threshold,
            "is_flagged": self.is_flagged,
            "confidence": self.confidence,
        }


def probability_to_score(
    probability: float,
    reference_probability: float = 0.5,
    *,
    policy: RiskPolicy | None = None,
) -> float:
    """Map a calibrated probability onto the 0-100 risk index.

    Args:
        probability: calibrated fraud probability in [0, 1].
        reference_probability: probability that should map to a score of 50.
            Train-time this is the tuned decision threshold.
        policy: risk policy supplying the scaling mode and temperature.
    """
    policy = policy or RiskPolicy()
    p = _clamp(float(probability), 0.0, 1.0)
    reference = _clamp(float(reference_probability), _EPS, 1.0 - _EPS)

    if policy.score_mode == "probability":
        score = 100.0 * p
    else:
        z = (_logit(p) - _logit(reference)) / policy.temperature
        score = 100.0 * _sigmoid(z)

    return round(_clamp(score, 0.0, 100.0), 2)


def score_to_level(score: float, policy: RiskPolicy | None = None) -> str:
    """Classify a 0-100 score into Low / Medium / High risk."""
    policy = policy or RiskPolicy()
    if score < policy.medium_score:
        return "Low"
    if score < policy.high_score:
        return "Medium"
    return "High"


def _confidence(score: float, policy: RiskPolicy) -> str:
    """How far the score sits from the nearest band boundary."""
    distance = min(abs(score - policy.medium_score), abs(score - policy.high_score), 50.0)
    if distance >= 15:
        return "high"
    if distance >= 6:
        return "medium"
    return "borderline"


def assess_risk(
    probability: float,
    *,
    calibrated_probability: float | None = None,
    decision_threshold: float = 0.5,
    policy: RiskPolicy | None = None,
) -> RiskAssessment:
    """Build a complete risk assessment for one prediction.

    Args:
        probability: raw model probability (kept for auditability).
        calibrated_probability: calibrated probability; falls back to ``probability``.
        decision_threshold: tuned threshold that maps to a risk score of 50.
        policy: band configuration.
    """
    policy = policy or RiskPolicy()
    calibrated = probability if calibrated_probability is None else calibrated_probability
    score = probability_to_score(
        calibrated, reference_probability=decision_threshold, policy=policy
    )
    return RiskAssessment(
        score=score,
        level=score_to_level(score, policy),
        probability=round(float(probability), 6),
        calibrated_probability=round(float(calibrated), 6),
        decision_threshold=float(decision_threshold),
        is_flagged=score >= 50.0,
        confidence=_confidence(score, policy),
    )
