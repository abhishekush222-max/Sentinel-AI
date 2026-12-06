"""PaySim loading, validation and the no-silent-substitution guarantee."""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import load_paysim
from src.synthetic_data import generate_demo_transactions


def test_missing_dataset_fails_with_download_instructions(tmp_path):
    missing = tmp_path / "paysim.csv"
    with pytest.raises(FileNotFoundError) as excinfo:
        load_paysim(missing)
    message = str(excinfo.value)
    assert "kaggle" in message.lower()
    assert "dataset/paysim.csv" in message


def test_loads_valid_csv_and_tags_provenance(tmp_path):
    frame = generate_demo_transactions(n_rows=400, fraud_rate=0.05, seed=1)
    path = tmp_path / "paysim.csv"
    frame.to_csv(path, index=False)

    bundle = load_paysim(path)

    assert bundle.tag == "PAYSIM"
    assert bundle.rows == 400
    assert bundle.fraud_rows == int(frame["isFraud"].sum())
    assert bundle.frame["type"].isin(
        {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
    ).all()
    assert bundle.frame["isFraud"].isin([0, 1]).all()
    # Rows are ordered by simulated time after loading.
    assert bundle.frame["step"].is_monotonic_increasing
    assert bundle.summary()["fraud_rate"] > 0


def test_stratified_sampling_retains_fraud(tmp_path):
    frame = generate_demo_transactions(n_rows=800, fraud_rate=0.08, seed=2)
    path = tmp_path / "paysim.csv"
    frame.to_csv(path, index=False)

    bundle = load_paysim(path, sample_rows=200, max_fraud_rows=20)
    assert bundle.rows <= 220
    assert bundle.fraud_rows > 0


def test_rejects_csv_with_wrong_schema(tmp_path):
    path = tmp_path / "broken.csv"
    pd.DataFrame({"amount": [10.0], "type": ["TRANSFER"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_paysim(path)
