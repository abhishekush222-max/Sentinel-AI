"""End-to-end inference layer."""

from __future__ import annotations

import numpy as np
import pytest

from src.predict import FraudPredictor, ModelNotFoundError


@pytest.fixture(scope="module")
def predictor(model_dir):
    return FraudPredictor.load()


def test_load_missing_artifact_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        FraudPredictor.load(tmp_path)
    assert FraudPredictor.try_load(tmp_path) is None


def test_predict_returns_complete_result(predictor, sample_transaction):
    result = predictor.predict_one(sample_transaction)

    assert 0.0 <= result["probability"] <= 1.0
    assert 0.0 <= result["calibrated_probability"] <= 1.0
    assert 0.0 <= result["risk_score"] <= 100.0
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert result["prediction"] in {0, 1}
    assert result["prediction_label"] in {"Fraudulent", "Legitimate"}
    assert result["reasons"], "Every prediction should carry at least one reason"
    assert isinstance(result["explanation"], list)
    assert result["model_name"]
    assert result["dataset_tag"] == "SYNTHETIC_DEMO"


def test_risk_level_matches_score(predictor, sample_transaction):
    for amount in (10.0, 5_000.0, 900_000.0):
        payload = {**sample_transaction, "amount": amount}
        result = predictor.predict_one(payload)
        score = result["risk_score"]
        expected = "Low" if score < 31 else "Medium" if score < 71 else "High"
        assert result["risk_level"] == expected


def test_explanation_contributions_are_signed(predictor, sample_transaction):
    result = predictor.predict_one(sample_transaction)
    for item in result["explanation"]:
        assert item["direction"] in {"increases_risk", "decreases_risk"}
        assert np.isfinite(item["contribution"])
        assert np.isfinite(item["value"])


def test_batch_prediction_and_missing_columns(predictor):
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "type": "TRANSFER",
                "amount": 100_000,
                "oldbalanceOrg": 100_000,
                "newbalanceOrig": 0,
                "oldbalanceDest": 0,
                "newbalanceDest": 0,
                "step": 100,
            },
            {"type": "PAYMENT", "amount": 25.0},  # missing balances
        ]
    )
    results = predictor.predict_frame(frame)
    assert len(results) == 2
    assert all(0 <= r["risk_score"] <= 100 for r in results)


def test_predictor_info(predictor):
    info = predictor.info()
    assert info["model_name"]
    assert info["risk_policy"]["medium_score"] == 31
    assert info["risk_policy"]["high_score"] == 71
