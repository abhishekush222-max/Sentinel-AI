"""Data loading, validation and leakage-safe splitting.

The dataset contract is the public PaySim schema. If the file is missing we
fail loudly with download instructions instead of substituting random data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DATASET_TAG_REAL,
    PAYSIM_DOWNLOAD_URL,
    PAYSIM_REQUIRED_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from .feature_engineering import FraudFeatureEngineer, NUMERIC_RAW_COLUMNS

PAYSIM_DTYPES: dict[str, str] = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "object",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "object",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


@dataclass
class DatasetBundle:
    """A loaded transaction table plus provenance metadata."""

    frame: pd.DataFrame
    tag: str
    source: str
    notes: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return int(len(self.frame))

    @property
    def fraud_rows(self) -> int:
        return int(self.frame[TARGET_COLUMN].sum())

    def summary(self) -> dict[str, object]:
        return {
            "source": self.source,
            "dataset_tag": self.tag,
            "rows": self.rows,
            "fraud_rows": self.fraud_rows,
            "fraud_rate": round(self.fraud_rows / max(self.rows, 1), 6),
            "notes": self.notes,
        }


@dataclass
class DataSplit:
    """Train / validation / test partitions.

    Validation is used for threshold tuning and probability calibration;
    test is touched exactly once, by ``evaluation.py``.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def counts(self) -> dict[str, object]:
        return {
            "train": int(len(self.X_train)),
            "validation": int(len(self.X_val)),
            "test": int(len(self.X_test)),
            "train_fraud": int(self.y_train.sum()),
            "validation_fraud": int(self.y_val.sum()),
            "test_fraud": int(self.y_test.sum()),
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_paysim(
    path: str | Path,
    *,
    sample_rows: int | None = None,
    max_fraud_rows: int | None = None,
    random_state: int = RANDOM_STATE,
    drop_duplicates: bool = False,
) -> DatasetBundle:
    """Load and validate a PaySim CSV.

    Args:
        path: CSV path.
        sample_rows: If given, keep every fraud row (up to ``max_fraud_rows``)
            and randomly sample legitimate rows so the total is roughly this
            size. Sampling happens *before* the train/test split and is
            stratified by label, which does not leak information.
        max_fraud_rows: Cap on retained fraud rows when sampling.
        drop_duplicates: Drop exact duplicate rows (off by default – on 6.3M
            rows it is slow, and duplicates are not a fraud signal).
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}.\n"
            "Sentinel AI expects the PaySim dataset and will not fabricate it.\n"
            f"1. Download from {PAYSIM_DOWNLOAD_URL}\n"
            f"2. Place the CSV at {csv_path} (the file is usually named PS_20174392719_1491204439457_log.csv)\n"
            "3. Re-run training: python -m src.train --data dataset/paysim.csv\n"
            "For a clearly-labelled synthetic smoke test instead, run:\n"
            "  python scripts/bootstrap_demo.py"
        )

    frame = pd.read_csv(csv_path, dtype=PAYSIM_DTYPES)

    missing = [c for c in PAYSIM_REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Basic integrity: target must be binary, amounts non-negative.
    frame = frame[frame[TARGET_COLUMN].isin([0, 1])].copy()
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype("int8")
    frame["amount"] = frame["amount"].clip(lower=0)
    frame["type"] = frame["type"].astype(str).str.upper()

    if drop_duplicates:
        frame = frame.drop_duplicates()

    if sample_rows and sample_rows < len(frame):
        frame = _stratified_sample(
            frame,
            sample_rows=sample_rows,
            max_fraud_rows=max_fraud_rows,
            random_state=random_state,
        )

    frame = frame.sort_values("step").reset_index(drop=True)
    return DatasetBundle(
        frame=frame,
        tag=DATASET_TAG_REAL,
        source=str(csv_path),
        notes=(
            "Public PaySim synthetic dataset (Kaggle: ealaxi/paysim1). "
            "Labels are generated by the simulator, not real bank data."
        ),
    )


def _stratified_sample(
    frame: pd.DataFrame,
    *,
    sample_rows: int,
    max_fraud_rows: int | None,
    random_state: int,
) -> pd.DataFrame:
    fraud = frame[frame[TARGET_COLUMN] == 1]
    legit = frame[frame[TARGET_COLUMN] == 0]

    if max_fraud_rows is not None and len(fraud) > max_fraud_rows:
        fraud = fraud.sample(max_fraud_rows, random_state=random_state)

    legit_needed = max(sample_rows - len(fraud), 1)
    if legit_needed < len(legit):
        legit = legit.sample(legit_needed, random_state=random_state)

    return (
        pd.concat([fraud, legit])
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_dataset(
    frame: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    validation_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
) -> DataSplit:
    """Stratified train/validation/test split performed BEFORE any fitting.

    ``test_size`` is taken from the whole dataset first; ``validation_size`` is
    then taken from what remains. With the defaults that is roughly 64% train /
    16% validation / 20% test. Everything stateful (imputation values, feature
    medians, scaler stats, SMOTE) is fitted later and only on ``X_train``.
    """
    from sklearn.model_selection import train_test_split

    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' is required")

    features = frame.drop(columns=[c for c in (TARGET_COLUMN, "isFlaggedFraud") if c in frame])
    target = frame[TARGET_COLUMN].astype(int)

    X_pool, X_test, y_pool, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool,
        y_pool,
        test_size=validation_size,
        stratify=y_pool,
        random_state=random_state,
    )
    return DataSplit(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def build_model_pipeline(estimator, *, scale: bool = False) -> Pipeline:
    """Feature engineering + imputation (+ scaling) + estimator.

    ``scale`` should be True for distance/coefficient based models
    (logistic regression) and False for tree ensembles, which do not need it.
    """
    steps: list[tuple[str, object]] = [
        ("features", FraudFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def coerce_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise an inference payload to the training schema."""
    out = frame.copy()
    if "type" not in out.columns:
        out["type"] = "UNKNOWN"
    out["type"] = out["type"].astype(str).str.upper().str.strip()
    for column in NUMERIC_RAW_COLUMNS:
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


__all__ = [
    "DatasetBundle",
    "DataSplit",
    "build_model_pipeline",
    "coerce_input",
    "load_paysim",
    "split_dataset",
]
