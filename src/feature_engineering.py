"""Feature engineering for the PaySim transaction schema.

Everything is implemented as a scikit-learn transformer so the exact same code
path runs during training and during inference. That is the main defence
against train/serve skew.

Leakage rules honoured here
---------------------------
* The transformer is *fitted on the training split only*; the per-type amount
  medians learned in ``fit`` never see validation/test rows.
* No target-derived features (no target encoding, no fraud-rate aggregates).
* ``nameOrig`` / ``nameDest`` are deliberately dropped: they are high-cardinality
  account identifiers whose inclusion would let a tree memorise individual
  accounts. In production they would be replaced by time-windowed aggregates
  computed strictly from the past.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# PaySim transaction types. UNKNOWN is added defensively for live input.
TRANSACTION_TYPES: tuple[str, ...] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
    "UNKNOWN",
)

NUMERIC_RAW_COLUMNS: tuple[str, ...] = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
)

_EPS = 1.0


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Turn raw PaySim columns into model-ready numeric features.

    Args:
        drop_identifiers: unused accounts columns are ignored either way, this
            flag simply documents intent and keeps the API explicit.
    """

    def __init__(self, normalize_type: bool = True) -> None:
        self.normalize_type = normalize_type

    # ------------------------------------------------------------------ #
    # sklearn API
    # ------------------------------------------------------------------ #
    def fit(self, X: pd.DataFrame, y=None) -> "FraudFeatureEngineer":
        frame = self._coerce(X)
        # Median amount per transaction type, learned on TRAIN ONLY.
        self.type_medians_ = (
            frame.groupby("type")["amount"].median().reindex(TRANSACTION_TYPES).fillna(0.0)
        )
        # Global fallback for unseen types.
        self.global_median_ = float(frame["amount"].median() or 0.0)
        self.n_features_in_ = len(frame.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "type_medians_"):
            raise RuntimeError("FraudFeatureEngineer must be fitted before transform()")

        frame = self._coerce(X)
        amount = frame["amount"].clip(lower=0)
        old_org = frame["oldbalanceOrg"]
        new_org = frame["newbalanceOrig"]
        old_dest = frame["oldbalanceDest"]
        new_dest = frame["newbalanceDest"]

        out = pd.DataFrame(index=frame.index)

        # --- raw-ish scale features -------------------------------------- #
        out["amount_log"] = np.log1p(amount)
        out["step_hour"] = (frame["step"] % 24).astype(float)
        out["step_day"] = (frame["step"] // 24).astype(float)

        # --- balance-consistency features (the core PaySim fraud signal) -- #
        # In a consistent transaction: new = old - amount for the origin and
        # new = old + amount for the destination. Deviations are suspicious.
        out["error_balance_orig"] = old_org - amount - new_org
        out["error_balance_dest"] = new_dest - old_dest - amount
        out["abs_error_balance_orig"] = out["error_balance_orig"].abs()

        # Account drained to zero by this transaction.
        out["orig_balance_zeroed"] = ((new_org <= 0) & (amount > 0)).astype(float)
        out["dest_balance_unchanged"] = (
            ((old_dest == 0) & (new_dest == 0) & (amount > 0)).astype(float)
        )

        # Relative size of the transaction versus both balances.
        out["amount_to_orig_balance"] = amount / (old_org.abs() + _EPS)
        out["amount_to_dest_balance"] = amount / (old_dest.abs() + _EPS)
        out["orig_balance_before"] = np.log1p(old_org.clip(lower=0))
        out["dest_balance_before"] = np.log1p(old_dest.clip(lower=0))

        # How unusual is this amount for its transaction type?
        medians = frame["type"].map(self.type_medians_).fillna(self.global_median_)
        out["amount_vs_type_median"] = amount / (medians.abs() + _EPS)

        # --- categorical flags ------------------------------------------- #
        for txn_type in TRANSACTION_TYPES:
            out[f"type_{txn_type}"] = (frame["type"] == txn_type).astype(float)
        out["is_transfer_or_cashout"] = frame["type"].isin(
            ["TRANSFER", "CASH_OUT"]
        ).astype(float)
        out["is_large_amount"] = (amount >= 200_000).astype(float)

        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = [
            "amount_log",
            "step_hour",
            "step_day",
            "error_balance_orig",
            "error_balance_dest",
            "abs_error_balance_orig",
            "orig_balance_zeroed",
            "dest_balance_unchanged",
            "amount_to_orig_balance",
            "amount_to_dest_balance",
            "orig_balance_before",
            "dest_balance_before",
            "amount_vs_type_median",
        ]
        names += [f"type_{t}" for t in TRANSACTION_TYPES]
        names += ["is_transfer_or_cashout", "is_large_amount"]
        return np.asarray(names, dtype=object)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _coerce(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FraudFeatureEngineer expects a pandas DataFrame")

        frame = X.copy()

        # Missing raw columns are created as NaN so the imputer downstream can
        # handle them instead of the whole request failing.
        for column in NUMERIC_RAW_COLUMNS:
            if column not in frame.columns:
                frame[column] = np.nan
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        if "type" not in frame.columns:
            frame["type"] = "UNKNOWN"
        if self.normalize_type:
            frame["type"] = (
                frame["type"].astype("string").str.upper().str.strip().fillna("UNKNOWN")
            )
            frame["type"] = frame["type"].where(
                frame["type"].isin(TRANSACTION_TYPES), "UNKNOWN"
            )
        return frame


# Human-readable description of each engineered feature, used by the
# explainability layer to turn SHAP values into sentences.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "amount_log": "transaction amount (log scale)",
    "step_hour": "hour of day (PaySim step modulo 24)",
    "step_day": "day index of the simulation",
    "error_balance_orig": "origin balance does not reconcile with the amount",
    "error_balance_dest": "destination balance does not reconcile with the amount",
    "abs_error_balance_orig": "size of the origin balance discrepancy",
    "orig_balance_zeroed": "origin account emptied by this transaction",
    "dest_balance_unchanged": "destination balance unchanged despite a debit",
    "amount_to_orig_balance": "amount relative to the origin account balance",
    "amount_to_dest_balance": "amount relative to the destination account balance",
    "orig_balance_before": "origin account balance before the transaction",
    "dest_balance_before": "destination account balance before the transaction",
    "amount_vs_type_median": "amount compared with the typical amount for its type",
    "type_CASH_IN": "transaction type is CASH_IN",
    "type_CASH_OUT": "transaction type is CASH_OUT",
    "type_DEBIT": "transaction type is DEBIT",
    "type_PAYMENT": "transaction type is PAYMENT",
    "type_TRANSFER": "transaction type is TRANSFER",
    "type_UNKNOWN": "transaction type is unknown",
    "is_transfer_or_cashout": "money-movement type (TRANSFER / CASH_OUT)",
    "is_large_amount": "amount is at or above 200,000",
}
