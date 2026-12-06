"""SQLite persistence for transaction predictions and training runs.

Only derived, non-identifying fields are stored: account identifiers are masked
with a SHA-256 prefix, and no raw customer data is ever written.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ..config import DATASET_TAG_REAL, get_database_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    step INTEGER,
    txn_type TEXT NOT NULL,
    amount REAL NOT NULL,
    oldbalance_org REAL,
    newbalance_orig REAL,
    oldbalance_dest REAL,
    newbalance_dest REAL,
    name_orig_masked TEXT,
    name_dest_masked TEXT,
    prediction INTEGER NOT NULL,
    is_fraud_label INTEGER,
    probability REAL NOT NULL,
    calibrated_probability REAL,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    decision_threshold REAL,
    confidence TEXT,
    model_name TEXT,
    model_version TEXT,
    dataset_tag TEXT NOT NULL,
    latency_ms REAL,
    reasons_json TEXT,
    explanation_json TEXT,
    anomaly_score REAL
);

CREATE INDEX IF NOT EXISTS idx_transactions_created_at ON transactions (created_at);
CREATE INDEX IF NOT EXISTS idx_transactions_risk_level ON transactions (risk_level);
CREATE INDEX IF NOT EXISTS idx_transactions_flagged ON transactions (prediction);

CREATE TABLE IF NOT EXISTS model_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    dataset_tag TEXT NOT NULL,
    dataset_rows INTEGER,
    threshold REAL,
    metrics_json TEXT NOT NULL,
    confusion_json TEXT,
    features_json TEXT,
    notes TEXT
);
"""


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection with WAL enabled and rows as mappings."""
    path = Path(db_path) if db_path else get_database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Create tables if they do not exist."""
    path = Path(db_path) if db_path else get_database_path()
    with get_connection(path) as connection:
        connection.executescript(SCHEMA)
    return path


def mask_account(value: Any) -> str | None:
    """Pseudo-mask an account identifier: keep a short hash, never the raw id."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"acct_{digest}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def insert_transaction(record: dict[str, Any], db_path: str | Path | None = None) -> int:
    """Persist one prediction. Returns the new row id."""
    payload = {
        "created_at": record.get("created_at") or _utc_now(),
        "step": record.get("step"),
        "txn_type": record.get("txn_type") or record.get("type") or "UNKNOWN",
        "amount": float(record.get("amount", 0.0)),
        "oldbalance_org": record.get("oldbalanceOrg"),
        "newbalance_orig": record.get("newbalanceOrig"),
        "oldbalance_dest": record.get("oldbalanceDest"),
        "newbalance_dest": record.get("newbalanceDest"),
        "name_orig_masked": mask_account(record.get("nameOrig")),
        "name_dest_masked": mask_account(record.get("nameDest")),
        "prediction": int(record.get("prediction", 0)),
        "is_fraud_label": record.get("is_fraud_label"),
        "probability": float(record.get("probability", 0.0)),
        "calibrated_probability": record.get("calibrated_probability"),
        "risk_score": float(record.get("risk_score", 0.0)),
        "risk_level": record.get("risk_level", "Low"),
        "decision_threshold": record.get("decision_threshold"),
        "confidence": record.get("confidence"),
        "model_name": record.get("model_name"),
        "model_version": record.get("model_version"),
        "dataset_tag": record.get("dataset_tag", DATASET_TAG_REAL),
        "latency_ms": record.get("latency_ms"),
        "reasons_json": json.dumps(record.get("reasons", [])),
        "explanation_json": json.dumps(record.get("explanation", [])),
        "anomaly_score": record.get("anomaly_score"),
    }

    columns = ", ".join(payload)
    placeholders = ", ".join(f":{key}" for key in payload)
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            f"INSERT INTO transactions ({columns}) VALUES ({placeholders})", payload
        )
        return int(cursor.lastrowid)


def list_transactions(
    *,
    limit: int = 50,
    offset: int = 0,
    risk_level: str | None = None,
    flagged_only: bool = False,
    search: str | None = None,
    min_score: float | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Paginated transaction history with basic filters."""
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))

    clauses: list[str] = []
    params: list[Any] = []
    if risk_level and risk_level.lower() != "all":
        clauses.append("risk_level = ?")
        params.append(risk_level.capitalize())
    if flagged_only:
        clauses.append("prediction = 1")
    if min_score is not None:
        clauses.append("risk_score >= ?")
        params.append(float(min_score))
    if search:
        term = f"%{search.strip().lower()}%"
        clauses.append(
            "(LOWER(txn_type) LIKE ? OR LOWER(name_orig_masked) LIKE ? "
            "OR LOWER(name_dest_masked) LIKE ? OR CAST(id AS TEXT) LIKE ?)"
        )
        params.extend([term, term, term, term])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_connection(db_path) as connection:
        total = connection.execute(
            f"SELECT COUNT(*) AS n FROM transactions {where}", params
        ).fetchone()["n"]
        rows = connection.execute(
            f"SELECT * FROM transactions {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()

    return {
        "total": int(total),
        "limit": limit,
        "offset": offset,
        "items": [_row_to_transaction(row) for row in rows],
    }


def _row_to_transaction(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["reasons"] = json.loads(item.pop("reasons_json") or "[]")
    item["explanation"] = json.loads(item.pop("explanation_json") or "[]")
    return item


def analytics(db_path: str | Path | None = None, *, recent_limit: int = 10) -> dict[str, Any]:
    """Aggregate KPIs and chart series for the dashboard."""
    with get_connection(db_path) as connection:
        totals = connection.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                COALESCE(SUM(prediction), 0) AS fraud_detected,
                COALESCE(AVG(risk_score), 0) AS avg_risk_score,
                COALESCE(SUM(amount), 0) AS total_amount,
                COALESCE(SUM(CASE WHEN risk_level = 'High' THEN 1 ELSE 0 END), 0) AS high_risk,
                COALESCE(SUM(CASE WHEN risk_level = 'Medium' THEN 1 ELSE 0 END), 0) AS medium_risk,
                COALESCE(SUM(CASE WHEN risk_level = 'Low' THEN 1 ELSE 0 END), 0) AS low_risk,
                COALESCE(SUM(amount * prediction), 0) AS flagged_amount
            FROM transactions
            """
        ).fetchone()

        by_type = connection.execute(
            """
            SELECT txn_type,
                   COUNT(*) AS transactions,
                   COALESCE(SUM(prediction), 0) AS flagged,
                   COALESCE(AVG(risk_score), 0) AS avg_risk_score,
                   COALESCE(SUM(amount), 0) AS volume
            FROM transactions
            GROUP BY txn_type
            ORDER BY transactions DESC
            """
        ).fetchall()

        timeline = connection.execute(
            """
            SELECT substr(created_at, 1, 10) AS day,
                   COUNT(*) AS transactions,
                   COALESCE(SUM(prediction), 0) AS flagged,
                   COALESCE(AVG(risk_score), 0) AS avg_risk_score
            FROM transactions
            GROUP BY day
            ORDER BY day
            """
        ).fetchall()

        score_bands = connection.execute(
            """
            SELECT CASE
                     WHEN risk_score < 30 THEN '0-29'
                     WHEN risk_score < 50 THEN '30-49'
                     WHEN risk_score < 70 THEN '50-69'
                     WHEN risk_score < 85 THEN '70-84'
                     ELSE '85-100'
                   END AS band,
                   COUNT(*) AS transactions
            FROM transactions
            GROUP BY band
            """
        ).fetchall()

        latest = connection.execute(
            "SELECT * FROM transactions ORDER BY id DESC LIMIT ?", (recent_limit,)
        ).fetchall()

        latest_run = connection.execute(
            "SELECT * FROM model_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()

        dataset_tags = connection.execute(
            "SELECT dataset_tag, COUNT(*) AS n FROM transactions GROUP BY dataset_tag"
        ).fetchall()

    total = int(totals["total_transactions"] or 0)
    fraud = int(totals["fraud_detected"] or 0)
    summary = {
        "total_transactions": total,
        "fraud_detected": fraud,
        "fraud_detection_rate": round(fraud / total, 4) if total else 0.0,
        "high_risk": int(totals["high_risk"] or 0),
        "medium_risk": int(totals["medium_risk"] or 0),
        "low_risk": int(totals["low_risk"] or 0),
        "avg_risk_score": round(float(totals["avg_risk_score"] or 0), 2),
        "total_volume": round(float(totals["total_amount"] or 0), 2),
        "flagged_volume": round(float(totals["flagged_amount"] or 0), 2),
    }

    def _band_value(band_name: str) -> int:
        for row in score_bands:
            if row["band"] == band_name:
                return int(row["transactions"])
        return 0

    return {
        "summary": summary,
        "by_type": [dict(row) for row in by_type],
        "timeline": [dict(row) for row in timeline],
        "score_distribution": {
            "0-29": _band_value("0-29"),
            "30-49": _band_value("30-49"),
            "50-69": _band_value("50-69"),
            "70-84": _band_value("70-84"),
            "85-100": _band_value("85-100"),
        },
        "recent_transactions": [_row_to_transaction(row) for row in latest],
        "dataset_tags": {row["dataset_tag"]: int(row["n"]) for row in dataset_tags},
        "latest_model_run": _row_to_model_run(latest_run) if latest_run else None,
    }


def insert_model_run(
    *,
    model_name: str,
    dataset_tag: str,
    metrics: dict[str, Any],
    model_version: str | None = None,
    dataset_rows: int | None = None,
    threshold: float | None = None,
    confusion: dict[str, Any] | None = None,
    features: list[str] | None = None,
    notes: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO model_runs
                (created_at, model_name, model_version, dataset_tag, dataset_rows,
                 threshold, metrics_json, confusion_json, features_json, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now(),
                model_name,
                model_version,
                dataset_tag,
                dataset_rows,
                threshold,
                json.dumps(metrics, default=float),
                json.dumps(confusion or {}, default=float),
                json.dumps(features or []),
                notes,
            ),
        )
        return int(cursor.lastrowid)


def latest_model_run(db_path: str | Path | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM model_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return _row_to_model_run(row) if row else None


def _row_to_model_run(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
    item["confusion"] = json.loads(item.pop("confusion_json") or "{}")
    item["features"] = json.loads(item.pop("features_json") or "[]")
    return item


def transaction_stats(db_path: str | Path | None = None) -> dict[str, int]:
    """Lightweight counts used by the health endpoint."""
    with get_connection(db_path) as connection:
        row = connection.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()
    return {"transactions": int(row["n"])}
