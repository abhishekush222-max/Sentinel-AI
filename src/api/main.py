"""Sentinel AI – FastAPI inference service.

Endpoints
---------
GET  /health             service, model and database status
POST /predict            score one transaction, persist it, return the explanation
GET  /transactions       paginated prediction history with filters
GET  /analytics          aggregated KPIs and chart series
GET  /model-performance  comparison metrics, curves and confusion matrix
GET  /model-info         active artifact metadata

Run with:
    uvicorn src.api.main:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config import DATASET_TAG_REAL, METRICS_ARTIFACT, MODELS_DIR, get_database_path
from ..database import db
from ..predict import FraudPredictor

logger = logging.getLogger("sentinel.api")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s"
)

STARTED_AT = time.time()
MAX_BALANCE = 1e12


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class TransactionInput(BaseModel):
    """A single transaction in PaySim schema."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "step": 412,
                "type": "TRANSFER",
                "amount": 250000.0,
                "oldbalanceOrg": 250000.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,
                "nameOrig": "C1234567890",
                "nameDest": "M987654321",
            }
        },
    )

    step: int = Field(0, ge=0, le=10_000, description="Time step (PaySim: 1 step = 1 hour)")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"] = Field(
        ..., description="Transaction type"
    )
    amount: float = Field(..., gt=0, le=MAX_BALANCE, description="Transaction amount")
    oldbalanceOrg: float = Field(..., ge=0, le=MAX_BALANCE)
    newbalanceOrig: float = Field(..., ge=0, le=MAX_BALANCE)
    oldbalanceDest: float = Field(..., ge=0, le=MAX_BALANCE)
    newbalanceDest: float = Field(..., ge=0, le=MAX_BALANCE)
    nameOrig: str | None = Field(None, max_length=64, description="Optional, masked on storage")
    nameDest: str | None = Field(None, max_length=64, description="Optional, masked on storage")
    isFraud: Literal[0, 1] | None = Field(
        None, description="Optional ground-truth label, stored for evaluation only"
    )

    @field_validator("nameOrig", "nameDest")
    @classmethod
    def _strip_names(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    prediction: int
    prediction_label: Literal["Fraudulent", "Legitimate"]
    probability: float
    calibrated_probability: float
    risk_score: float
    risk_level: Literal["Low", "Medium", "High"]
    confidence: str
    decision_threshold: float
    reasons: list[str]
    explanation: list[FeatureContribution]
    anomaly_score: float | None = None
    is_anomaly: bool | None = None
    model_name: str
    model_version: str
    dataset_tag: str
    latency_ms: float
    scored_at: str
    transaction_id: int | None = None
    disclaimer: str = (
        "Model output is decision support, not proof of fraud. "
        "Verify flagged transactions through standard review."
    )


# --------------------------------------------------------------------------- #
# App lifecycle
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db(get_database_path())
    predictor = FraudPredictor.try_load()
    app.state.predictor = predictor
    if predictor is None:
        logger.warning("No model artifact found in %s – /predict will return 503", MODELS_DIR)
    else:
        logger.info(
            "Loaded %s (%s) trained on %s",
            predictor.artifact.model_name,
            predictor.artifact.model_version,
            predictor.artifact.dataset_tag,
        )
    yield


app = FastAPI(
    title="Sentinel AI – Fraud Detection API",
    description=(
        "Machine-learning service for financial transaction fraud detection with "
        "calibrated risk scoring and SHAP explanations.\n\n"
        "**Educational prototype.** Trained on simulated transaction data. "
        "Predictions are decision support, not proof of fraud."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid transaction payload",
            "errors": json.loads(json.dumps(exc.errors(), default=str)),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check the API logs."},
    )


def _predictor(request: Request) -> FraudPredictor:
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "No trained model is loaded. Run "
                "'python -m src.train --data dataset/paysim.csv' "
                "(or 'python scripts/bootstrap_demo.py' for the tagged demo), "
                "then restart the API."
            ),
        )
    return predictor


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", tags=["meta"], summary="Service index")
def index() -> dict[str, Any]:
    return {
        "service": "Sentinel AI Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": [
            "/health",
            "/predict",
            "/transactions",
            "/analytics",
            "/model-performance",
            "/model-info",
        ],
    }


@app.get("/health", tags=["meta"], summary="Health and readiness")
def health(request: Request) -> dict[str, Any]:
    predictor = getattr(request.app.state, "predictor", None)
    database_ok = True
    try:
        db.transaction_stats(get_database_path())
    except Exception as exc:  # pragma: no cover
        database_ok = False
        logger.warning("Database health check failed: %s", exc)

    return {
        "status": "ok" if predictor is not None and database_ok else "degraded",
        "model_loaded": predictor is not None,
        "database_ok": database_ok,
        "model": None if predictor is None else predictor.info()["model_name"],
        "model_version": None if predictor is None else predictor.artifact.model_version,
        "dataset_tag": None if predictor is None else predictor.artifact.dataset_tag,
        "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["inference"],
    summary="Score a transaction",
    responses={400: {"description": "Malformed request"}, 422: {"description": "Validation error"}, 503: {"description": "Model not loaded"}},
)
def predict(payload: TransactionInput, request: Request) -> PredictionResponse:
    predictor = _predictor(request)
    data = payload.model_dump()

    try:
        result = predictor.predict_one(data)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    # Persist the decision (masked identifiers, no raw account data).
    record = {
        **data,
        **result,
        "txn_type": result["type"],
        "is_fraud_label": data.get("isFraud"),
    }
    transaction_id: int | None
    try:
        transaction_id = db.insert_transaction(record, get_database_path())
    except Exception as exc:  # storage failure must not break inference
        logger.warning("Could not persist prediction: %s", exc)
        transaction_id = None

    logger.info(
        "Scored %s amount=%.2f risk=%.1f (%s) flagged=%s",
        result["type"],
        result["amount"] or 0.0,
        result["risk_score"],
        result["risk_level"],
        bool(result["prediction"]),
    )
    return PredictionResponse(**result, transaction_id=transaction_id)


@app.get("/transactions", tags=["history"], summary="Prediction history")
def transactions(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    risk_level: str | None = Query(None, pattern="^(?i)(low|medium|high|all)$"),
    flagged_only: bool = Query(False),
    search: str | None = Query(None, max_length=64),
    min_score: float | None = Query(None, ge=0, le=100),
) -> dict[str, Any]:
    try:
        return db.list_transactions(
            limit=limit,
            offset=offset,
            risk_level=risk_level,
            flagged_only=flagged_only,
            search=search,
            min_score=min_score,
            db_path=get_database_path(),
        )
    except Exception as exc:
        logger.exception("Transaction listing failed")
        raise HTTPException(status_code=500, detail="Could not read transaction history") from exc


@app.get("/analytics", tags=["analytics"], summary="Dashboard analytics")
def analytics(request: Request) -> dict[str, Any]:
    predictor = getattr(request.app.state, "predictor", None)
    try:
        payload = db.analytics(get_database_path())
    except Exception as exc:
        logger.exception("Analytics query failed")
        raise HTTPException(status_code=500, detail="Could not compute analytics") from exc

    payload["model"] = None if predictor is None else predictor.info()["model_name"]
    payload["model_version"] = (
        None if predictor is None else predictor.artifact.model_version
    )
    payload["dataset_tag"] = (
        DATASET_TAG_REAL if predictor is None else predictor.artifact.dataset_tag
    )
    payload["disclaimer"] = (
        "Educational prototype on simulated transaction data. "
        "Risk scores support review; they are not proof of fraud."
    )
    return payload


@app.get("/model-performance", tags=["model"], summary="Model evaluation report")
def model_performance(request: Request) -> dict[str, Any]:
    predictor = getattr(request.app.state, "predictor", None)
    metrics: dict[str, Any] | None = None

    if predictor is not None:
        metrics = predictor.artifact.metrics
    else:
        metrics_path = Path(MODELS_DIR) / METRICS_ARTIFACT
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    if not metrics:
        raise HTTPException(
            status_code=503,
            detail="No evaluation report available. Train a model first.",
        )

    return {
        "available": True,
        "model": None if predictor is None else predictor.artifact.model_name,
        "model_version": None if predictor is None else predictor.artifact.model_version,
        "dataset": metrics.get("dataset", {}),
        **metrics,
    }


@app.get("/model-info", tags=["model"], summary="Active model metadata")
def model_info(request: Request) -> dict[str, Any]:
    return _predictor(request).info()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=False)
