"""FastAPI contract tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(model_dir):
    from src.api.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["database_ok"] is True
    assert body["status"] == "ok"
    assert body["dataset_tag"] == "SYNTHETIC_DEMO"


def test_predict_scores_and_persists(client, sample_transaction):
    before = client.get("/transactions").json()["total"]

    response = client.post("/predict", json=sample_transaction)
    assert response.status_code == 200, response.text
    body = response.json()

    assert 0 <= body["risk_score"] <= 100
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["transaction_id"] is not None
    assert body["reasons"]
    assert body["explanation"]
    assert body["disclaimer"]

    after = client.get("/transactions").json()["total"]
    assert after == before + 1


def test_predict_rejects_invalid_payloads(client, sample_transaction):
    bad_type = {**sample_transaction, "type": "NOT_A_TYPE"}
    assert client.post("/predict", json=bad_type).status_code == 422

    negative = {**sample_transaction, "amount": -5}
    assert client.post("/predict", json=negative).status_code == 422

    missing = {"type": "TRANSFER", "amount": 100}
    assert client.post("/predict", json=missing).status_code == 422

    unknown_field = {**sample_transaction, "hacker": True}
    assert client.post("/predict", json=unknown_field).status_code == 422


def test_transactions_filters(client, sample_transaction):
    response = client.get("/transactions", params={"risk_level": "High", "limit": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["limit"] == 5
    assert all(item["risk_level"] == "High" for item in body["items"])

    searched = client.get("/transactions", params={"search": "transfer"})
    assert searched.status_code == 200

    invalid = client.get("/transactions", params={"risk_level": "extreme"})
    assert invalid.status_code == 422


def test_analytics(client, sample_transaction):
    client.post("/predict", json=sample_transaction)
    response = client.get("/analytics")
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total_transactions"] >= 1
    assert "by_type" in body
    assert "score_distribution" in body
    assert body["dataset_tag"] == "SYNTHETIC_DEMO"
    assert body["disclaimer"]


def test_model_performance(client):
    response = client.get("/model-performance")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert "comparison" in body
    assert "selected_model" in body
    assert body["selected_model"]["test"]["recall"] >= 0


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_name"]
