"""SQLite persistence behaviour."""

from __future__ import annotations

import sqlite3

import pytest

from src.database import db


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "sentinel.db"
    db.init_db(path)
    return path


def _record(**overrides):
    base = {
        "step": 100,
        "txn_type": "TRANSFER",
        "amount": 5000.0,
        "oldbalanceOrg": 5000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "nameOrig": "C1234567890",
        "nameDest": "M987654321",
        "prediction": 1,
        "probability": 0.91,
        "calibrated_probability": 0.88,
        "risk_score": 84.5,
        "risk_level": "High",
        "model_name": "test-model",
        "model_version": "v1",
        "dataset_tag": "SYNTHETIC_DEMO",
        "reasons": ["Drained the origin account."],
        "explanation": [{"feature": "orig_balance_zeroed", "contribution": 0.4}],
    }
    base.update(overrides)
    return base


def test_insert_and_list(db_path):
    row_id = db.insert_transaction(_record(), db_path)
    assert row_id > 0

    payload = db.list_transactions(db_path=db_path)
    assert payload["total"] == 1
    item = payload["items"][0]
    assert item["risk_level"] == "High"
    assert item["prediction"] == 1
    assert item["reasons"] == ["Drained the origin account."]


def test_account_identifiers_are_masked(db_path):
    db.insert_transaction(_record(), db_path)
    with sqlite3.connect(db_path) as connection:
        stored = connection.execute("SELECT * FROM transactions").fetchone()
        columns = [c[0] for c in connection.execute("SELECT * FROM transactions").description]
    row = dict(zip(columns, stored))
    assert row["name_orig_masked"] != "C1234567890"
    assert row["name_orig_masked"].startswith("acct_")
    assert "C1234567890" not in str(row)


def test_filters_and_search(db_path):
    db.insert_transaction(_record(), db_path)
    db.insert_transaction(
        _record(txn_type="PAYMENT", risk_level="Low", risk_score=4.0, prediction=0), db_path
    )

    high = db.list_transactions(risk_level="High", db_path=db_path)
    assert high["total"] == 1

    flagged = db.list_transactions(flagged_only=True, db_path=db_path)
    assert flagged["total"] == 1

    payment = db.list_transactions(search="payment", db_path=db_path)
    assert payment["total"] == 1


def test_analytics_aggregates(db_path):
    db.insert_transaction(_record(), db_path)
    db.insert_transaction(
        _record(txn_type="PAYMENT", risk_level="Low", risk_score=10.0, prediction=0, amount=500.0),
        db_path,
    )

    analytics = db.analytics(db_path)
    summary = analytics["summary"]
    assert summary["total_transactions"] == 2
    assert summary["fraud_detected"] == 1
    assert summary["fraud_detection_rate"] == pytest.approx(0.5)
    assert summary["high_risk"] == 1
    assert summary["total_volume"] == pytest.approx(5500.0)
    assert len(analytics["by_type"]) == 2
    assert sum(analytics["score_distribution"].values()) == 2
    assert analytics["dataset_tags"] == {"SYNTHETIC_DEMO": 2}


def test_model_run_roundtrip(db_path):
    run_id = db.insert_model_run(
        model_name="XGBoost",
        dataset_tag="PAYSIM",
        metrics={"test": {"recall": 0.7}},
        threshold=0.5,
        dataset_rows=1000,
        db_path=db_path,
    )
    assert run_id > 0
    latest = db.latest_model_run(db_path)
    assert latest is not None
    assert latest["model_name"] == "XGBoost"
    assert latest["metrics"]["test"]["recall"] == 0.7


def test_pagination_limits(db_path):
    for _ in range(5):
        db.insert_transaction(_record(), db_path)
    page = db.list_transactions(limit=2, offset=0, db_path=db_path)
    assert len(page["items"]) == 2
    assert page["total"] == 5
