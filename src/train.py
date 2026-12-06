"""Training CLI: compare models, tune the decision threshold, persist artifacts.

Usage
-----
    python -m src.train --data dataset/paysim.csv
    python -m src.train --data dataset/paysim.csv --sample 250000 --max-fraud 3000
    python -m src.train --synthetic --rows 25000          # clearly-labelled demo only

Protocol (guards against leakage)
---------------------------------
1. Stratified split (20% test, then 20% of the rest for validation) before any fit.
2. Feature medians, imputation values and scaling are fitted on TRAIN only.
3. SMOTE is applied to the transformed TRAIN matrix only – never to validation,
   test, or the raw feature fitting step.
4. The decision threshold and probability calibration are fitted on VALIDATION.
5. The test split is scored exactly once, for the selected model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .calibration import ProbabilityCalibrator
from .config import (
    DEFAULT_HIGH_SCORE,
    DEFAULT_MAX_FRAUD_ROWS,
    DEFAULT_MEDIUM_SCORE,
    DEFAULT_SAMPLE_ROWS,
    DEMO_NOTICE_ARTIFACT,
    METRICS_ARTIFACT,
    MODEL_ARTIFACT,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    THRESHOLD_F_BETA,
    get_database_path,
)
from .database import db
from .evaluation import (
    comparison_row,
    compute_metrics,
    confusion,
    curve_payload,
    tune_threshold,
)
from .explainability import ExplanationService
from .preprocessing import DataSplit, build_model_pipeline, load_paysim, split_dataset
from .synthetic_data import load_demo_bundle

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# SMOTE target ratio: minority rows become 10% of the majority class. Full
# 1:1 balancing would synthesise ~250k fake fraud rows and distort the model.
SMOTE_SAMPLING_STRATEGY = 0.10


# --------------------------------------------------------------------------- #
# Candidate definitions
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    name: str
    pipeline: Any
    use_smote: bool
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    threshold_info: dict[str, float] = field(default_factory=dict)


def build_candidates(y_train: pd.Series, *, quick: bool = False) -> list[Candidate]:
    """Instantiate the four comparison models with imbalance handling."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    seed = RANDOM_STATE
    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    scale_pos_weight = negatives / max(positives, 1)

    logistic = build_model_pipeline(
        LogisticRegression(
            max_iter=3000,
            solver="lbfgs",
            C=0.5,
            class_weight=None,
            random_state=seed,
        ),
        scale=True,
    )
    forest = build_model_pipeline(
        RandomForestClassifier(
            n_estimators=120 if quick else 350,
            max_depth=18,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    )
    xgb_params = dict(
        n_estimators=150 if quick else 500,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.8,
        min_child_weight=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=seed,
    )
    gradient_boost = build_model_pipeline(
        XGBClassifier(scale_pos_weight=scale_pos_weight, **xgb_params)
    )
    gradient_boost_smote = build_model_pipeline(XGBClassifier(**xgb_params))

    return [
        Candidate("Logistic Regression + SMOTE", logistic, use_smote=True),
        Candidate("Random Forest + SMOTE", forest, use_smote=True),
        Candidate("XGBoost (scale_pos_weight)", gradient_boost, use_smote=False),
        Candidate("XGBoost + SMOTE", gradient_boost_smote, use_smote=True),
    ]


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #
def fit_candidate(
    candidate: Candidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    smote_strategy: float = SMOTE_SAMPLING_STRATEGY,
) -> Candidate:
    """Fit preprocessing on train only, then optionally SMOTE the matrix."""
    pipeline = candidate.pipeline
    preprocess = pipeline[:-1]
    estimator = pipeline.steps[-1][1]

    matrix = np.asarray(preprocess.fit_transform(X_train), dtype=float)
    labels = np.asarray(y_train, dtype=int)

    if candidate.use_smote:
        matrix, labels = _apply_smote(matrix, labels, smote_strategy)

    estimator.fit(matrix, labels)
    return candidate


def _apply_smote(
    matrix: np.ndarray,
    labels: np.ndarray,
    sampling_strategy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE the training matrix. Falls back to the raw data when impossible."""
    from imblearn.over_sampling import SMOTE

    positives = int(labels.sum())
    if positives < 6 or positives == len(labels):
        print("    ! SMOTE skipped (not enough minority samples in this split)")
        return matrix, labels

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=min(5, positives - 1),
        random_state=RANDOM_STATE,
    )
    resampled_x, resampled_y = smote.fit_resample(matrix, labels)
    print(
        f"    SMOTE: {len(labels):,} -> {len(resampled_y):,} rows "
        f"({int(resampled_y.sum()):,} fraud)"
    )
    return resampled_X_safe(resampled_x), resampled_y


def resampled_X_safe(matrix: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(matrix, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def predict_proba(pipeline, X: pd.DataFrame) -> np.ndarray:
    matrix = np.asarray(pipeline[:-1].transform(X), dtype=float)
    return pipeline.steps[-1][1].predict_proba(matrix)[:, 1]


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def compare_candidates(
    candidates: list[Candidate],
    split: DataSplit,
) -> list[dict[str, Any]]:
    """Fit each model and score it on the validation split."""
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        print(f"  -> {candidate.name}")
        started = time.perf_counter()
        fit_candidate(candidate, split.X_train, split.y_train)

        val_probs = predict_proba(candidate.pipeline, split.X_val)
        threshold_info = tune_threshold(
            split.y_val.to_numpy(), val_probs, beta=THRESHOLD_F_BETA
        )
        val_metrics = compute_metrics(
            split.y_val.to_numpy(), val_probs, threshold_info["threshold"]
        )
        candidate.validation_metrics = val_metrics
        candidate.threshold_info = threshold_info
        elapsed = time.perf_counter() - started

        print(
            f"     threshold={threshold_info['threshold']:.3f}  "
            f"recall={val_metrics['recall']:.3f}  precision={val_metrics['precision']:.3f}  "
            f"F1={val_metrics['f1']:.3f}  PR-AUC={val_metrics['pr_auc']:.3f}  "
            f"({elapsed:.1f}s)"
        )
        rows.append(comparison_row(candidate.name, val_metrics))
    return rows


def select_best(candidates: list[Candidate]) -> Candidate:
    """Pick the model that best satisfies the recall-first objective."""

    def score(candidate: Candidate) -> tuple[float, float, float]:
        metrics = candidate.validation_metrics
        return (
            float(metrics.get("f2", 0.0)),
            float(metrics.get("pr_auc", 0.0)),
            float(metrics.get("roc_auc", 0.0)),
        )

    return max(candidates, key=score)


# --------------------------------------------------------------------------- #
# Isolation Forest
# --------------------------------------------------------------------------- #
def train_isolation_forest(
    split: DataSplit,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Unsupervised anomaly detector, evaluated as a standalone ranker."""
    from sklearn.ensemble import IsolationForest

    print("  -> Isolation Forest (unsupervised)")
    pipeline = build_model_pipeline(
        IsolationForest(
            n_estimators=100 if quick else 250,
            contamination="auto",
            max_samples="auto",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )
    pipeline.fit(split.X_train)

    val_scores = _anomaly_scores(pipeline, split.X_val)
    # Operational threshold: flag the top-scoring 1% of validation transactions.
    operational_threshold = float(np.quantile(val_scores, 0.99))

    test_scores = _anomaly_scores(pipeline, split.X_test)
    metrics = compute_metrics(
        split.y_test.to_numpy(), test_scores, threshold=operational_threshold
    )
    print(
        f"     anomaly ROC-AUC={metrics['roc_auc']:.3f}  PR-AUC={metrics['pr_auc']:.3f}  "
        f"precision={metrics['precision']:.3f}  recall={metrics['recall']:.3f}"
    )
    return {
        "pipeline": pipeline,
        "threshold": operational_threshold,
        "metrics": metrics,
        "comparison_row": comparison_row("Isolation Forest (unsupervised)", metrics),
    }


def _anomaly_scores(pipeline, frame: pd.DataFrame) -> np.ndarray:
    raw = pipeline.named_steps["model"].decision_function(pipeline[:-1].transform(frame))
    return 1.0 / (1.0 + np.exp(raw * 4.0))


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "-" for ch in text).strip("-")


def _library_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for module_name in ("numpy", "pandas", "sklearn", "xgboost", "imblearn", "shap"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:  # pragma: no cover
            versions[module_name] = "missing"
    return versions


def save_artifacts(
    *,
    selected: Candidate,
    calibrator: ProbabilityCalibrator,
    threshold: float,
    split: DataSplit,
    bundle_summary: dict[str, Any],
    dataset_tag: str,
    metrics_payload: dict[str, Any],
    shap_importance: list[dict[str, Any]],
    shap_background: np.ndarray,
    anomaly: dict[str, Any],
    models_dir: Path,
) -> tuple[Path, str, str]:
    models_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    model_version = f"{_slug(selected.name)}-{timestamp}"

    feature_names = list(
        selected.pipeline.named_steps["features"].get_feature_names_out()
    )

    artifact = {
        "pipeline": selected.pipeline,
        "calibrator": calibrator,
        "threshold": threshold,
        "model_name": selected.name,
        "model_version": model_version,
        "feature_names": feature_names,
        "dataset_tag": dataset_tag,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_summary": bundle_summary,
        "metrics": metrics_payload,
        "shap_importance": shap_importance,
        "shap_background": shap_background,
        "anomaly_pipeline": anomaly.get("pipeline"),
        "anomaly_threshold": anomaly.get("threshold"),
        "calibration": calibrator.summary(),
        "library_versions": _library_versions(),
        "split": split.counts(),
        "risk_policy": {
            "medium_score": DEFAULT_MEDIUM_SCORE,
            "high_score": DEFAULT_HIGH_SCORE,
        },
    }

    model_path = models_dir / MODEL_ARTIFACT
    joblib.dump(artifact, model_path, compress=3)
    (models_dir / METRICS_ARTIFACT).write_text(
        json.dumps(metrics_payload, indent=2, default=float), encoding="utf-8"
    )
    return model_path, model_version, timestamp


def _write_demo_notice(models_dir: Path) -> None:
    (models_dir / DEMO_NOTICE_ARTIFACT).write_text(
        "SYNTHETIC DEMO MODEL\n"
        "===================\n"
        "This artifact was trained on synthetic demo data generated by\n"
        "src/synthetic_data.py, NOT on the PaySim dataset.\n\n"
        "Metrics from this model are pipeline smoke-test numbers only and must\n"
        "not be presented as PaySim or real-world performance.\n\n"
        "To train on PaySim:\n"
        "  1. Download https://www.kaggle.com/datasets/ealaxi/paysim1\n"
        "  2. Place the CSV at dataset/paysim.csv\n"
        "  3. python -m src.train --data dataset/paysim.csv\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run_training(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    models_dir = Path(args.out)

    # 1. Data ------------------------------------------------------------- #
    if args.synthetic:
        print("=" * 78)
        print("WARNING: --synthetic trains on generated DEMO data, not PaySim.")
        print("Metrics will be tagged SYNTHETIC_DEMO and must not be reported as")
        print("PaySim or real-world results.")
        print("=" * 78)
        bundle = load_demo_bundle(n_rows=args.rows, seed=RANDOM_STATE)
    else:
        bundle = load_paysim(
            args.data, sample_rows=args.sample, max_fraud_rows=args.max_fraud
        )

    print(f"Dataset: {bundle.tag}  rows={bundle.rows:,}  fraud={bundle.fraud_rows:,} "
          f"({bundle.fraud_rows / max(bundle.rows, 1):.3%})")

    # 2. Split ------------------------------------------------------------ #
    split = split_dataset(
        bundle.frame,
        test_size=args.test_size,
        validation_size=args.validation_size,
    )
    print(f"Split: {split.counts()}")

    # 3. Candidate comparison (validation) -------------------------------- #
    print("\n[1/5] Training and comparing models on the validation split")
    candidates = build_candidates(split.y_train, quick=args.quick)
    if args.models:
        wanted = {m.strip().lower() for m in args.models.split(",")}
        candidates = [
            c for c in candidates if any(token in _slug(c.name) for token in wanted)
        ]
        if not candidates:
            raise SystemExit("No candidate matched --models")

    comparison = compare_candidates(candidates, split)
    selected = select_best(candidates)
    print(f"\nSelected: {selected.name} (highest validation F2, then PR-AUC)")

    # 4. Calibration + threshold on validation ---------------------------- #
    print("\n[2/5] Calibrating probabilities and tuning the threshold on validation")
    raw_val = predict_proba(selected.pipeline, split.X_val)
    calibrator = ProbabilityCalibrator().fit(raw_val, split.y_val.to_numpy())
    calibrated_val = calibrator.transform(raw_val)
    threshold_info = tune_threshold(
        split.y_val.to_numpy(), calibrated_val, beta=THRESHOLD_F_BETA
    )
    threshold = float(threshold_info["threshold"])
    validation_metrics = compute_metrics(
        split.y_val.to_numpy(), calibrated_val, threshold
    )
    print(
        f"  calibration={calibrator.summary()}  threshold={threshold:.3f}  "
        f"recall={validation_metrics['recall']:.3f}  precision={validation_metrics['precision']:.3f}"
    )

    # 5. Single test evaluation ------------------------------------------- #
    print("\n[3/5] Evaluating the selected model on the held-out test split (once)")
    raw_test = predict_proba(selected.pipeline, split.X_test)
    calibrated_test = calibrator.transform(raw_test)
    test_metrics = compute_metrics(split.y_test.to_numpy(), calibrated_test, threshold)
    test_confusion = confusion(split.y_test.to_numpy(), calibrated_test, threshold)
    curves = curve_payload(split.y_test.to_numpy(), calibrated_test)
    print(
        f"  recall={test_metrics['recall']:.3f}  precision={test_metrics['precision']:.3f}  "
        f"F1={test_metrics['f1']:.3f}  ROC-AUC={test_metrics['roc_auc']:.3f}  "
        f"PR-AUC={test_metrics['pr_auc']:.3f}"
    )
    print(f"  confusion: {test_confusion}")

    # 6. Isolation Forest + SHAP ------------------------------------------ #
    print("\n[4/5] Training the Isolation Forest anomaly detector")
    anomaly = train_isolation_forest(split, quick=args.quick)

    print("\n[5/5] Computing SHAP feature importance")
    test_matrix = np.asarray(selected.pipeline[:-1].transform(split.X_test), dtype=float)
    explainer = ExplanationService(
        estimator=selected.pipeline.steps[-1][1],
        feature_names=list(
            selected.pipeline.named_steps["features"].get_feature_names_out()
        ),
        background=np.asarray(selected.pipeline[:-1].transform(split.X_train[:200])),
    )
    shap_importance = explainer.mean_abs_importance(test_matrix, max_rows=300)
    if not shap_importance:
        print(f"  ! SHAP unavailable: {explainer.error}")
    else:
        top = ", ".join(item["label"] for item in shap_importance[:3])
        print(f"  Top signals: {top}")

    # 7. Persist ---------------------------------------------------------- #
    metrics_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": bundle.summary(),
        "split": split.counts(),
        "comparison_metric_split": "validation",
        "comparison": comparison,
        "isolation_forest": {
            "metrics": anomaly["metrics"],
            "threshold": anomaly["threshold"],
            "note": (
                "Unsupervised detector evaluated as a standalone ranker on the test "
                "split; scores are not calibrated probabilities."
            ),
        },
        "selected_model": {
            "name": selected.name,
            "reason": "Highest validation F2 (recall-weighted), then PR-AUC.",
            "validation": validation_metrics,
            "validation_threshold_search": threshold_info,
            "test": test_metrics,
            "test_confusion": test_confusion,
            "test_curves": curves,
        },
        "calibration": calibrator.summary(),
        "shap_importance": shap_importance,
        "risk_policy": {
            "medium_score": DEFAULT_MEDIUM_SCORE,
            "high_score": DEFAULT_HIGH_SCORE,
            "note": "Score 50 equals the tuned decision threshold.",
        },
        "threshold_f_beta": THRESHOLD_F_BETA,
        "training_seconds": None,
    }

    shap_background = np.asarray(
        selected.pipeline[:-1].transform(split.X_train[:100]), dtype=float
    )
    model_path, model_version, timestamp = save_artifacts(
        selected=selected,
        calibrator=calibrator,
        threshold=threshold,
        split=split,
        bundle_summary=bundle.summary(),
        dataset_tag=bundle.tag,
        metrics_payload=metrics_payload,
        shap_importance=shap_importance,
        shap_background=shap_background,
        anomaly=anomaly,
        models_dir=models_dir,
    )
    metrics_payload["training_seconds"] = round(time.perf_counter() - started, 1)
    (models_dir / METRICS_ARTIFACT).write_text(
        json.dumps(metrics_payload, indent=2, default=float), encoding="utf-8"
    )

    if bundle.tag != "PAYSIM":
        _write_demo_notice(models_dir)

    # 8. Database --------------------------------------------------------- #
    if not args.no_db:
        try:
            db.init_db(get_database_path())
            db.insert_model_run(
                model_name=selected.name,
                model_version=model_version,
                dataset_tag=bundle.tag,
                dataset_rows=bundle.rows,
                threshold=threshold,
                metrics=metrics_payload,
                confusion=test_confusion,
                features=[item["feature"] for item in shap_importance],
                notes=bundle.notes,
            )
            print(f"  Model run recorded in {get_database_path()}")
        except Exception as exc:  # pragma: no cover - non-fatal
            print(f"  ! Could not record model run: {exc}")

    print(
        f"\nSaved {model_path} ({model_path.stat().st_size / 1e6:.1f} MB) "
        f"as {model_version} in {metrics_payload['training_seconds']}s"
    )
    return metrics_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.train",
        description="Train and compare Sentinel AI fraud detection models.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Path to the PaySim CSV")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Train on generated demo data (clearly tagged, never for reporting metrics)",
    )
    parser.add_argument(
        "--rows", type=int, default=25_000, help="Rows to generate with --synthetic"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=DEFAULT_SAMPLE_ROWS,
        help="Stratified row sample from PaySim (default: %(default)s)",
    )
    parser.add_argument(
        "--max-fraud", type=int, default=DEFAULT_MAX_FRAUD_ROWS,
        help="Cap fraud rows retained when sampling",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=MODELS_DIR, help="Artifact directory")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated subset")
    parser.add_argument("--quick", action="store_true", help="Smaller ensembles (smoke test)")
    parser.add_argument("--no-db", action="store_true", help="Skip recording the run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.data and not Path(args.data).exists():
        print(
            f"Dataset not found: {args.data}\n"
            "Download PaySim from https://www.kaggle.com/datasets/ealaxi/paysim1 and "
            "save it as dataset/paysim.csv."
        )
        return 2
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
