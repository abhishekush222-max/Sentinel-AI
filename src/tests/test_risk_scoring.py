"""Risk scoring engine behaviour."""

from __future__ import annotations

import pytest

from src.risk_scoring import (
    RiskPolicy,
    assess_risk,
    probability_to_score,
    score_to_level,
)


def test_score_is_bounded_and_monotonic():
    probabilities = [0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.999, 1.0]
    scores = [probability_to_score(p, 0.5) for p in probabilities]
    assert all(0 <= s <= 100 for s in scores)
    assert scores == sorted(scores)
    # A probability equal to the reference maps to the mid-point.
    assert probability_to_score(0.5, 0.5) == pytest.approx(50.0, abs=0.01)


def test_reference_probability_controls_the_midpoint():
    assert probability_to_score(0.05, 0.05) == pytest.approx(50.0, abs=0.01)
    assert probability_to_score(0.5, 0.05) > 90


def test_bands_follow_specification():
    policy = RiskPolicy(medium_score=31, high_score=71)
    assert score_to_level(0, policy) == "Low"
    assert score_to_level(30.9, policy) == "Low"
    assert score_to_level(31, policy) == "Medium"
    assert score_to_level(70.9, policy) == "Medium"
    assert score_to_level(71, policy) == "High"
    assert score_to_level(100, policy) == "High"


def test_custom_thresholds_are_honoured():
    policy = RiskPolicy(medium_score=20, high_score=60)
    assert score_to_level(25, policy) == "Medium"
    assert score_to_level(65, policy) == "High"


def test_invalid_policy_is_rejected():
    with pytest.raises(ValueError):
        RiskPolicy(medium_score=80, high_score=40)
    with pytest.raises(ValueError):
        RiskPolicy(score_mode="nonsense")


def test_assess_risk_flags_at_threshold():
    low = assess_risk(0.02, decision_threshold=0.5)
    assert low.level == "Low"
    assert low.is_flagged is False

    high = assess_risk(0.97, decision_threshold=0.5)
    assert high.level == "High"
    assert high.is_flagged is True
    # Raw and calibrated probabilities are both preserved.
    assert high.probability == pytest.approx(0.97)
    assert high.calibrated_probability == pytest.approx(0.97)


def test_probability_score_mode():
    policy = RiskPolicy(score_mode="probability")
    assert probability_to_score(0.42, 0.5, policy=policy) == pytest.approx(42.0)
