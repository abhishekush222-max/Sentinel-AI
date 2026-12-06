"""Shared test fixtures.

A small but genuine logistic-regression artifact is trained on synthetic demo
rows so the serving layer is exercised end to end without the PaySim download
or a slow XGBoost fit. Artifacts live in a dedicated test directory that is
wiped when the session starts.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_DIR = Path(__file__).resolve().parent / ".pytest_artifacts"
MODELS_DIR = TEST_DIR / "models"
DB_PATH = TEST_DIR / "sentinel_test.db"
DATASET_DIR = TEST_DIR / "dataset"

# Configure storage BEFORE src.config is imported anywhere.
TEST_DIR.mkdir(parents=True, exist_ok=True)
for path in (DB_PATH, DB_PATH.with_suffix(".db-wal"), DB_PATH.with_suffix(".db-shm")):
    path.unlink(missing_ok=True)
os.environ["SENTINEL_MODELS_DIR"] = str(MODELS_DIR)
os.environ["SENTINEL_DB_PATH"] = str(DB_PATH)
os.environ["SENTINEL_DATASET_DIR"] = str(DATASET_DIR)


@pytest.fixture(scope="session")
def model_dir() -> Path:
    """Fit and persist a minimal but real model artifact."""
    from sklearn.linear_model import LogisticRegression

    from src.calibration import ProbabilityCalibrator
    from src.preprocessing import build_model_pipeline, split_dataset
    from src.synthetic_data import generate_demo_transactions

    shutil.rmtree(MODELS_DIR, ignore_errors=True)
    MODELS_DIR.mkdir(parents=True)

    frame = generate_demo_transactions(n_rows=1500, fraud_rate=0.06, seed=7)
    split = split_dataset(frame, test_size=0.25, validation_size=0.2, random_state=7)

    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=7), scale=True
    )
    pipeline.fit(split.X_train, split.y_train)

    val_raw = pipeline[-1].predict_proba(pipeline[:-1].transform(split.X_val))[:, 1]
    test_raw = pipeline[-1].predict_proba(pipeline[:-1].transform(split.X_test))[:, 1]
    calibrator = ProbabilityCalibrator().fit(val_raw, split.y_val.to_numpy())
    calibrated = calibrator.transform(test_raw)

    from src.evaluation import compute_metrics

    test_metrics = compute_metrics(split.y_test.to_numpy(), calibrated, 0.5)
    importance = [
        {"feature": "error_balance_orig", "label": "origin balance discrepancy", "importance": 0.3}
    ]
    metrics = {
        "dataset": {"rows": len(frame), "dataset_tag": "SYNTHETIC_DEMO"},
        "comparison": [
            {
                "model": "Logistic Regression (test fixture)",
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "roc_auc": test_metrics["roc_auc"],
                "pr_auc": test_metrics["pr_auc"],
                "threshold": 0.5,
                "false_positives": test_metrics["false_positives"],
                "false_negatives": test_metrics["false_negatives"],
            }
        ],
        "selected_model": {
            "name": "Logistic Regression (test fixture)",
            "test": test_metrics,
            "test_confusion": {
                "true_negatives": test_metrics["true_negatives"],
                "false_positives": test_metrics["false_positives"],
                "false_negatives": test_metrics["false_negatives"],
                "true_positives": test_metrics["true_positives"],
            },
            "test_curves": {
                "roc": [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 0.2, "tpr": 0.7}],
                "pr": [{"recall": 1.0, "precision": 0.2}, {"recall": 0.4, "precision": 0.8}],
            },
        },
        "shap_importance": importance,
    }

    artifact = {
        "pipeline": pipeline,
        "calibrator": calibrator,
        "threshold": 0.5,
        "model_name": "Logistic Regression (test fixture)",
        "model_version": "test-1",
        "feature_names": list(pipeline.named_steps["features"].get_feature_names_out()),
        "dataset_tag": "SYNTHETIC_DEMO",
        "trained_at": "2026-01-01T00:00:00+00:00",
        "dataset_summary": {"rows": len(frame), "dataset_tag": "SYNTHETIC_DEMO"},
        "metrics": metrics,
        "shap_importance": importance,
        "shap_background": np.asarray(pipeline[:-1].transform(split.X_train[:60]), dtype=float),
        "anomaly_pipeline": None,
        "anomaly_threshold": None,
        "calibration": calibrator.summary(),
    }
    joblib.dump(artifact, MODELS_DIR / "sentinel_model.joblib")
    (MODELS_DIR / "metrics.json").write_text("{}", encoding="utf-8")
    return MODELS_DIR


@pytest.fixture()
def sample_transaction() -> dict:
    return {
        "step": 412,
        "type": "TRANSFER",
        "amount": 250_000.0,
        "oldbalanceOrg": 250_000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "nameOrig": "C1234567890",
        "nameDest": "M987654321",
    }
