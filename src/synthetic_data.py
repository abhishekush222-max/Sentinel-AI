"""Synthetic demo transaction generator.

IMPORTANT
---------
This module exists **only** so the project can be smoke-tested and demoed
without the 470 MB PaySim download. It is *not* a replacement for the real
dataset and every row, model artifact and database record it produces is tagged
``SYNTHETIC_DEMO``. Metrics computed on this data say nothing about PaySim or
real-world performance, and the dashboard shows a warning banner whenever the
active model was trained on it.

The generator mimics the structure that makes PaySim learnable:
fraudulent transactions are money-movement types (TRANSFER/CASH_OUT) that drain
an origin account, whose balance reconciliation is inconsistent, and whose
destination account does not reflect the credit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATASET_TAG_SYNTHETIC, TARGET_COLUMN

_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
_WEIGHTS = (0.30, 0.30, 0.08, 0.24, 0.08)


def generate_demo_transactions(
    n_rows: int = 25_000,
    fraud_rate: float = 0.006,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate PaySim-schema rows with a deliberately learnable fraud signal.

    Returns a DataFrame with the exact columns of the PaySim CSV. The caller is
    responsible for tagging the data as synthetic (see ``load_demo_bundle``).
    """
    if n_rows < 100:
        raise ValueError("n_rows must be >= 100")
    if not 0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")

    rng = np.random.default_rng(seed)
    n_fraud = max(int(round(n_rows * fraud_rate)), 25)
    n_legit = n_rows - n_fraud

    legit = _generate_legit(rng, n_legit)
    fraud = _generate_fraud(rng, n_fraud)

    frame = pd.concat([legit, fraud], ignore_index=True)
    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    frame["isFlaggedFraud"] = ((frame["amount"] > 200_000) & (frame[TARGET_COLUMN] == 1)).astype(
        "int8"
    )
    frame["step"] = frame["step"].astype("int32")
    return frame


def _generate_legit(rng: np.random.Generator, n: int) -> pd.DataFrame:
    txn_type = rng.choice(_TYPES, size=n, p=_WEIGHTS)
    step = rng.integers(1, 745, size=n)
    amount = np.round(rng.lognormal(mean=7.0, sigma=1.1, size=n), 2)

    old_org = np.round(rng.lognormal(mean=8.0, sigma=1.3, size=n), 2)
    # Consistent accounting: the origin is debited by exactly the amount.
    amount = np.minimum(amount, old_org * 0.95)
    new_org = np.round(old_org - amount, 2)

    old_dest = np.where(rng.random(n) < 0.25, 0.0, rng.lognormal(7.5, 1.2, size=n))
    # Consistent credit for CASH_IN / TRANSFER / PAYMENT / DEBIT.
    new_dest = np.where(
        np.isin(txn_type, ["CASH_IN", "TRANSFER", "PAYMENT", "DEBIT"]),
        np.round(old_dest + amount, 2),
        old_dest,
    )

    return pd.DataFrame(
        {
            "step": step,
            "type": txn_type,
            "amount": np.round(amount, 2),
            "nameOrig": _account_ids(rng, n, "C"),
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": _account_ids(rng, n, "M"),
            "oldbalanceDest": np.round(old_dest, 2),
            "newbalanceDest": np.round(new_dest, 2),
            TARGET_COLUMN: np.zeros(n, dtype="int8"),
        }
    )


def _generate_fraud(rng: np.random.Generator, n: int) -> pd.DataFrame:
    txn_type = rng.choice(["TRANSFER", "CASH_OUT"], size=n, p=(0.45, 0.55))
    step = rng.integers(1, 745, size=n)

    # Fraudulent transfers are large relative to the account and drain it.
    old_org = np.round(rng.lognormal(mean=8.4, sigma=1.0, size=n), 2)
    drain = rng.random(n) < 0.75
    amount = np.where(drain, old_org, old_org * rng.uniform(0.4, 0.95, size=n))
    amount = np.maximum(np.round(amount, 2), 10.0)
    new_org = np.where(drain, 0.0, np.round(old_org - amount, 2))

    old_dest = np.where(rng.random(n) < 0.6, 0.0, rng.lognormal(7.0, 1.0, size=n))
    # The destination never receives the money (the classic PaySim signature).
    missing_credit = rng.random(n) < 0.7
    new_dest = np.where(
        missing_credit, np.round(old_dest, 2), np.round(old_dest + amount, 2)
    )

    return pd.DataFrame(
        {
            "step": step,
            "type": txn_type,
            "amount": np.round(amount, 2),
            "nameOrig": _account_ids(rng, n, "C"),
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": _account_ids(rng, n, "M"),
            "oldbalanceDest": np.round(old_dest, 2),
            "newbalanceDest": np.round(new_dest, 2),
            TARGET_COLUMN: np.ones(n, dtype="int8"),
        }
    )


def _account_ids(rng: np.random.Generator, n: int, prefix: str) -> list[str]:
    return [f"{prefix}{rng.integers(10_000_000, 99_999_999)}" for _ in range(n)]


def load_demo_bundle(n_rows: int = 25_000, seed: int = 42):
    """Return a ``DatasetBundle`` tagged as synthetic demo data."""
    from .preprocessing import DatasetBundle

    frame = generate_demo_transactions(n_rows=n_rows, seed=seed)
    return DatasetBundle(
        frame=frame,
        tag=DATASET_TAG_SYNTHETIC,
        source="src/synthetic_data.py",
        notes=(
            "SYNTHETIC DEMO DATA generated by Sentinel AI. Not PaySim and not real "
            "bank data. Use only to verify the pipeline end to end."
        ),
    )
