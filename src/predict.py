"""Inference layer shared by the FastAPI service and the Streamlit dashboard."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import (
    DATASET_TAG_REAL,
    DEFAULT_HIGH_SCORE,
    DEFAULT_MEDIUM_SCORE,
    MODEL_ARTIFACT,
    MODELS_DIR,
    TARGET_COLUMN,
)
from .explainability import ExplanationService, format_reasons
from .preprocessing import coerce_input
from .risk_scoring import RiskPolicy, assess_risk


class ModelNotFoundError(RuntimeError):
    """Raised when no trained artifact is available."""

    def __init__(self, models_dir: Path) -> None:
        super().__init__(
            f"No trained model found in {models_dir}. Train one first:\n"
            "  python -m src.train --data dataset/paysim.csv\n"
            "or, for a clearly-labelled synthetic demo:\n"
            "  python scripts/bootstrap_demo.py"
        )


@dataclass
class ModelArtifact:
    """Everything needed to serve predictions, as saved by ``train.py``."""

    pipeline: Any
    calibrator: Any
    threshold: float
    model_name: str
    model_version: str
    feature_names: list[str]
    dataset_tag: str = DATASET_TAG_REAL
    trained_at: str = ""
    dataset_summary: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    shap_importance: list[dict[str, Any]] = field(default_factory=list)
    shap_background: np.ndarray | None = None
    anomaly_pipeline: Any = None
    anomaly_threshold: float | None = None
    calibration: dict[str, Any] = field(default_factory=dict)


class FraudPredictor:
    """Loads a saved artifact and produces enriched predictions."""

    def __init__(self, artifact: ModelArtifact, models_dir: Path | None = None) -> None:
        self.artifact = artifact
        self.models_dir = models_dir or MODELS_DIR
        self.policy = RiskPolicy(
            medium_score=DEFAULT_MEDIUM_SCORE, high_score=DEFAULT_HIGH_SCORE
        )
        self._explainer: ExplanationService | None = None
        self._preprocess_step = artifact.pipeline[:-1]
        self._estimator = artifact.pipeline[-1]

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, models_dir: str | Path | None = None) -> "FraudPredictor":
        directory = Path(models_dir) if models_dir else MODELS_DIR
        path = directory / MODEL_ARTIFACT
        if not path.exists():
            raise ModelNotFoundError(directory)

        payload = joblib.load(path)
        if not isinstance(payload, dict) or "pipeline" not in payload:
            raise RuntimeError(f"Unexpected model artifact format at {path}")

        artifact = ModelArtifact(
            pipeline=payload["pipeline"],
            calibrator=payload["calibrator"],
            threshold=float(payload["threshold"]),
            model_name=payload.get("model_name", "unknown"),
            model_version=payload.get("model_version", "unknown"),
            feature_names=list(payload.get("feature_names", [])),
            dataset_tag=payload.get("dataset_tag", DATASET_TAG_REAL),
            trained_at=payload.get("trained_at", ""),
            dataset_summary=payload.get("dataset_summary", {}),
            metrics=payload.get("metrics", {}),
            shap_importance=payload.get("shap_importance", []),
            shap_background=payload.get("shap_background"),
            anomaly_pipeline=payload.get("anomaly_pipeline"),
            anomaly_threshold=payload.get("anomaly_threshold"),
            calibration=payload.get("calibration", {}),
        )
        return cls(artifact, models_dir=directory)

    @classmethod
    def try_load(cls, models_dir: str | Path | None = None) -> "FraudPredictor | None":
        try:
            return cls.load(models_dir)
        except (ModelNotFoundError, RuntimeError, OSError, KeyError):
            return None

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    @property
    def explainer(self) -> ExplanationService:
        if self._explainer is None:
            self._explainer = ExplanationService(
                estimator=self._estimator,
                feature_names=self.artifact.feature_names,
                background=self.artifact.shap_background,
            )
        return self._explainer

    def _transform(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self._preprocess_step.transform(frame)
        return np.asarray(matrix, dtype=float)

    def predict_frame(
        self,
        frame: pd.DataFrame,
        *,
        top_k: int = 6,
        explain: bool = True,
    ) -> list[dict[str, Any]]:
        """Score a DataFrame of raw PaySim-style rows."""
        if frame.empty:
            return []

        started = time.perf_counter()
        clean = coerce_input(frame)
        matrix = self._transform(clean)

        raw_probabilities = self._estimator.predict_proba(matrix)[:, 1]
        probabilities = self.artifact.calibrator.transform(raw_probabilities)

        explanations = (
            self.explainer.explain_batch(matrix, top_k=top_k)
            if explain
            else [[] for _ in range(len(clean))]
        )
        anomaly_scores = self._anomaly_scores(clean)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        per_row_ms = round(elapsed_ms / max(len(clean), 1), 3)

        results: list[dict[str, Any]] = []
        for index, (_, row) in enumerate(clean.iterrows()):
            raw_probability = float(raw_probabilities[index])
            probability = float(probabilities[index])
            risk = assess_risk(
                raw_probability,
                calibrated_probability=probability,
                decision_threshold=self.artifact.threshold,
                policy=self.policy,
            )
            explanation = explanations[index] if index < len(explanations) else []
            reasons = format_reasons(explanation)

            anomaly_score = anomaly_scores[index] if anomaly_scores is not None else None
            results.append(
                {
                    "prediction": int(risk.is_flagged),
                    "prediction_label": "Fraudulent" if risk.is_flagged else "Legitimate",
                    "probability": round(raw_probability, 6),
                    "calibrated_probability": round(probability, 6),
                    "risk_score": risk.score,
                    "risk_level": risk.level,
                    "confidence": risk.confidence,
                    "decision_threshold": self.artifact.threshold,
                    "reasons": reasons,
                    "explanation": explanation,
                    "anomaly_score": None if anomaly_score is None else round(anomaly_score, 6),
                    "is_anomaly": (
                        None
                        if anomaly_score is None
                        else bool(
                            self.artifact.anomaly_threshold is not None
                            and anomaly_score >= self.artifact.anomaly_threshold
                        )
                    ),
                    "model_name": self.artifact.model_name,
                    "model_version": self.artifact.model_version,
                    "dataset_tag": self.artifact.dataset_tag,
                    "latency_ms": per_row_ms,
                    "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "step": _as_int(row.get("step")),
                    "type": str(row.get("type", "UNKNOWN")),
                    "amount": _as_float(row.get("amount")),
                    "oldbalanceOrg": _as_float(row.get("oldbalanceOrg")),
                    "newbalanceOrig": _as_float(row.get("newbalanceOrig")),
                    "oldbalanceDest": _as_float(row.get("oldbalanceDest")),
                    "newbalanceDest": _as_float(row.get("newbalanceDest")),
                    "nameOrig": _as_str(row.get("nameOrig")),
                    "nameDest": _as_str(row.get("nameDest")),
                }
            )
        return results

    def predict_one(self, payload: dict[str, Any], *, top_k: int = 6) -> dict[str, Any]:
        """Score a single transaction dictionary."""
        frame = pd.DataFrame([payload])
        label = payload.get(TARGET_COLUMN)
        result = self.predict_frame(frame, top_k=top_k)[0]
        if label is not None:
            result["is_fraud_label"] = int(label)
        return result

    def _anomaly_scores(self, frame: pd.DataFrame) -> np.ndarray | None:
        """Isolation Forest anomaly score, normalised to 0-1 (higher = odder)."""
        pipeline = self.artifact.anomaly_pipeline
        if pipeline is None:
            return None
        try:
            raw = pipeline.named_steps["model"].decision_function(
                pipeline[:-1].transform(frame)
            )
        except Exception:
            return None
        # decision_function: positive = normal. Flip and apply a logistic squash.
        return 1.0 / (1.0 + np.exp(raw * 4.0))

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #
    def info(self) -> dict[str, Any]:
        return {
            "model_name": self.artifact.model_name,
            "model_version": self.artifact.model_version,
            "trained_at": self.artifact.trained_at,
            "dataset_tag": self.artifact.dataset_tag,
            "dataset_summary": self.artifact.dataset_summary,
            "decision_threshold": self.artifact.threshold,
            "calibration": self.artifact.calibration,
            "metrics": self.artifact.metrics,
            "risk_policy": {
                "medium_score": self.policy.medium_score,
                "high_score": self.policy.high_score,
                "score_mode": self.policy.score_mode,
            },
            "explainability_available": True,
        }


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else number


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return None if number is None else int(number)


def _as_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value)
