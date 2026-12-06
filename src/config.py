"""Central configuration for Sentinel AI.

All paths and tunable policy values live here so that training, the API and the
dashboard agree on one source of truth. Values can be overridden with
environment variables without touching the code.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(os.getenv("SENTINEL_DATASET_DIR", PROJECT_ROOT / "dataset"))
MODELS_DIR = Path(os.getenv("SENTINEL_MODELS_DIR", PROJECT_ROOT / "models"))
DATABASE_DIR = Path(os.getenv("SENTINEL_DB_DIR", PROJECT_ROOT / "database"))
DB_PATH = Path(os.getenv("SENTINEL_DB_PATH", DATABASE_DIR / "sentinel.db"))

PAYSIM_FILENAME = "paysim.csv"
PAYSIM_PATH = DATASET_DIR / PAYSIM_FILENAME
PAYSIM_DOWNLOAD_URL = "https://www.kaggle.com/datasets/ealaxi/paysim1"

# Artifact names written by ``python -m src.train``.
MODEL_ARTIFACT = "sentinel_model.joblib"
METRICS_ARTIFACT = "metrics.json"
DEMO_NOTICE_ARTIFACT = "DEMO_NOTICE.txt"

# --------------------------------------------------------------------------- #
# Dataset contract
# --------------------------------------------------------------------------- #
TARGET_COLUMN = "isFraud"
PAYSIM_REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]

# These tags are persisted with every record so a synthetic demo can never be
# mistaken for PaySim results, in the database, the API or the dashboard.
DATASET_TAG_REAL = "PAYSIM"
DATASET_TAG_SYNTHETIC = "SYNTHETIC_DEMO"

# --------------------------------------------------------------------------- #
# Risk policy
# --------------------------------------------------------------------------- #
# Bands requested by the product specification:
#   0-30 low, 31-70 medium, 71-100 high.
DEFAULT_MEDIUM_SCORE = int(os.getenv("SENTINEL_MEDIUM_SCORE", "31"))
DEFAULT_HIGH_SCORE = int(os.getenv("SENTINEL_HIGH_SCORE", "71"))

# The score is a *risk index* derived from the calibrated fraud probability.
# ``reference_probability`` is the probability that maps to a score of 50 –
# by default the tuned decision threshold, so "score >= 50" and "flagged" mean
# the same thing.
RISK_SCORE_MODE = os.getenv("SENTINEL_RISK_SCORE_MODE", "calibrated_odds")
RISK_LOGIT_TEMPERATURE = float(os.getenv("SENTINEL_RISK_TEMPERATURE", "1.0"))

# --------------------------------------------------------------------------- #
# Training defaults
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20  # of the remaining training pool
DEFAULT_SAMPLE_ROWS = 250_000  # PaySim is ~6.3M rows; a sample keeps training fast
DEFAULT_MAX_FRAUD_ROWS = 3_000

# Optimise this beta when picking the decision threshold: beta=2 weights recall
# twice as heavily as precision, matching the "catch fraud first" requirement.
THRESHOLD_F_BETA = 2.0


def get_database_path() -> Path:
    """Return the configured SQLite path, creating its parent directory."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DB_PATH
