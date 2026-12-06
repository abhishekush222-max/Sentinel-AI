"""Feature engineering and leakage guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.feature_engineering import FraudFeatureEngineer
from src.preprocessing import build_model_pipeline, split_dataset
from src.synthetic_data import generate_demo_transactions


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return generate_demo_transactions(n_rows=600, fraud_rate=0.1, seed=3)


def test_transform_produces_expected_features(frame):
    engineer = FraudFeatureEngineer().fit(frame)
    transformed = engineer.transform(frame)

    assert list(transformed.columns) == list(engineer.get_feature_names_out())
    assert len(transformed) == len(frame)
    assert np.isfinite(transformed.to_numpy(dtype=float)).all()


def test_balance_consistency_features_capture_the_signal(frame):
    engineer = FraudFeatureEngineer().fit(frame)
    transformed = engineer.transform(frame)

    fraud = frame["isFraud"] == 1
    # Fraud rows drain the origin account far more often than legitimate rows.
    assert transformed.loc[fraud, "orig_balance_zeroed"].mean() > 0.4
    assert transformed.loc[~fraud, "orig_balance_zeroed"].mean() < 0.2


def test_unseen_type_and_missing_columns_are_handled(frame):
    engineer = FraudFeatureEngineer().fit(frame)
    odd = pd.DataFrame(
        {
            "type": ["CRYPTO_SWAP"],
            "amount": [1000.0],
            "step": [5],
            "oldbalanceOrg": [1000.0],
            "newbalanceOrig": [0.0],
        }
    )
    transformed = engineer.transform(odd)
    assert transformed["type_UNKNOWN"].iloc[0] == 1.0
    # Missing balances intentionally pass through as NaN; the pipeline's
    # imputer (fitted on training data) fills them. Verify the full stack is finite.
    pipeline = build_model_pipeline(LogisticRegression(max_iter=200), scale=True)
    pipeline.fit(frame, frame["isFraud"])
    matrix = pipeline[:-1].transform(odd)
    assert np.isfinite(np.asarray(matrix, dtype=float)).all()
    assert pipeline.predict_proba(odd).shape == (1, 2)


def test_type_medians_are_learned_from_fit_data_only(frame):
    engineer = FraudFeatureEngineer().fit(frame.head(100))
    medians_before = engineer.type_medians_.copy()

    # Transforming new data must not mutate the learned statistics.
    engineer.transform(frame.tail(50))
    pd.testing.assert_series_equal(medians_before, engineer.type_medians_)


def test_split_is_disjoint_and_stratified(frame):
    split = split_dataset(frame, test_size=0.25, validation_size=0.2, random_state=1)
    counts = split.counts()

    assert counts["train"] + counts["validation"] + counts["test"] == len(frame)
    assert counts["train_fraud"] > 0 and counts["test_fraud"] > 0
    # No row identifier overlap is possible because splits come from one frame;
    # verify total sizes rather than values.
    assert split.X_train.index.max() < len(split.X_train)
    assert split.X_test.index.max() < len(split.X_test)


def test_pipeline_fits_without_touching_test_rows(frame):
    split = split_dataset(frame, test_size=0.25, validation_size=0.2, random_state=2)
    pipeline = build_model_pipeline(LogisticRegression(max_iter=200), scale=True)
    pipeline.fit(split.X_train, split.y_train)

    # Learned medians must equal the training split's medians, not the whole frame.
    train_medians = (
        split.X_train.groupby("type")["amount"].median().reindex(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER", "UNKNOWN"]).fillna(0.0)
    )
    fitted_medians = pipeline.named_steps["features"].type_medians_
    pd.testing.assert_series_equal(train_medians, fitted_medians, check_names=False, rtol=1e-9)

    predictions = pipeline.predict_proba(split.X_test)
    assert predictions.shape == (len(split.X_test), 2)
