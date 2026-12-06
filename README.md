# 🛡️ Sentinel AI — Intelligent Financial Fraud Detection System

An end-to-end machine learning application that scores financial transactions for fraud,
converts calibrated probabilities into a 0–100 risk index, explains every decision with SHAP,
and serves the results through a FastAPI backend and a dark fintech dashboard.

> **Educational prototype.** Sentinel AI is trained on the public **PaySim** transaction
> simulation, not on real banking data. Predictions are decision support for human review and
> are never proof that fraud occurred. No real customer data is collected or stored.

---

## Table of contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Technology](#technology)
4. [Dataset](#dataset)
5. [Project structure](#project-structure)
6. [Setup](#setup)
7. [Running the application](#running-the-application)
8. [Training the models](#training-the-models)
9. [Machine learning methodology](#machine-learning-methodology)
10. [Risk scoring engine](#risk-scoring-engine)
11. [Explainable AI](#explainable-ai)
12. [API reference](#api-reference)
13. [Database](#database)
14. [Dashboard](#dashboard)
15. [Tests](#tests)
16. [On metrics and honesty](#on-metrics-and-honesty)
17. [Limitations](#limitations)
18. [Troubleshooting](#troubleshooting)

---

## What it does

| Capability | Where it lives |
|---|---|
| Detects potentially fraudulent transactions | `src/train.py`, `src/predict.py` |
| Produces a calibrated 0–100 risk score | `src/risk_scoring.py` |
| Applies fraud-appropriate thresholds (recall-first) | `src/evaluation.py` |
| Explains each decision with SHAP contributions | `src/explainability.py` |
| Provides REST inference with validation | `src/api/main.py` |
| Stores prediction history in SQLite | `src/database/db.py` |
| Presents analytics, monitoring and model diagnostics | `src/dashboard/app.py` |

The pipeline compares **Logistic Regression**, **Random Forest**, **XGBoost** and an
**Isolation Forest** anomaly detector, tunes a decision threshold on validation data, calibrates
probabilities, and evaluates the selected model exactly once on a held-out test split.

---

## Architecture

```
                    ┌──────────────────────────────┐
                    │   Streamlit dashboard        │
                    │   src/dashboard/app.py       │
                    └──────────────┬───────────────┘
                                   │ HTTP (httpx)
                    ┌──────────────▼───────────────┐
                    │   FastAPI service            │
                    │   src/api/main.py            │
                    └───────┬──────────────┬───────┘
                            │              │
             ┌──────────────▼───┐   ┌──────▼─────────────┐
             │ FraudPredictor   │   │ SQLite repository  │
             │ src/predict.py   │   │ src/database/db.py │
             └──────┬───────────┘   └──────┬─────────────┘
                    │                      │
        ┌───────────▼────────────┐   ┌─────▼──────────────┐
        │ joblib model artifact  │   │ database/          │
        │ pipeline + calibrator  │   │ sentinel.db        │
        │ threshold + metadata   │   └────────────────────┘
        └───────────┬────────────┘
                    │
        ┌───────────▼─────────────────────────────────────┐
        │ Offline training (src/train.py)                 │
        │ PaySim CSV → split → features → SMOTE(train)    │
        │ → compare 4 models → tune threshold (validation)│
        │ → calibrate → test once → SHAP → persist        │
        └─────────────────────────────────────────────────┘
```

---

## Technology

| Layer | Stack |
|---|---|
| Language | Python 3.10+ (developed and verified on Python 3.14 / Windows 11) |
| Data | NumPy, Pandas |
| ML | scikit-learn, XGBoost, imbalanced-learn (SMOTE), Isolation Forest |
| Explainability | SHAP |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, Plotly, Matplotlib (EDA notebook) |
| Storage | SQLite (standard library `sqlite3`) |
| Testing | pytest, FastAPI TestClient |

`requirements.txt` lists minimum versions; this build was tested with scikit-learn 1.9.1,
XGBoost 3.4.1, SHAP 0.54.1, Streamlit 1.68, FastAPI 0.165 and Pandas 3.1 on Python 3.14.

---

## Dataset

**PaySim** — synthetic mobile-money transactions: <https://www.kaggle.com/datasets/ealaxi/paysim1>

1. Download and extract the CSV (~470 MB, 6.36M rows, 744 simulated hours).
2. Rename it to `paysim.csv` and place it at `dataset/paysim.csv`.

Detailed instructions and the full schema are in [`dataset/README.md`](dataset/README.md).

**If the dataset is absent, training fails with an explicit message and a download link. The
project never silently substitutes random data.**

For an immediate software check you can train on generated demo data:

```bash
python scripts/bootstrap_demo.py
```

That data is tagged `SYNTHETIC_DEMO` in every artifact, database row and dashboard banner. Its
metrics describe the pipeline — **not** PaySim and **not** real-world performance.

---

## Project structure

```
Sentinel-AI/
├── dataset/                  # paysim.csv lives here (git-ignored) + schema docs
├── notebooks/
│   └── 01_eda.ipynb          # exploratory analysis, no fabricated results
├── models/                   # generated artifacts (git-ignored)
│   ├── sentinel_model.joblib
│   ├── metrics.json
│   └── DEMO_NOTICE.txt       # only when trained on synthetic demo data
├── database/                 # sentinel.db (git-ignored)
├── scripts/
│   └── bootstrap_demo.py     # train a clearly-labelled demo model
├── src/
│   ├── config.py             # paths, thresholds, constants
│   ├── preprocessing.py      # loading, validation, leakage-safe splits, pipelines
│   ├── feature_engineering.py# sklearn transformer with PaySim fraud features
│   ├── synthetic_data.py     # demo generator (explicitly tagged)
│   ├── calibration.py        # isotonic / Platt probability calibration
│   ├── train.py              # training + comparison CLI
│   ├── predict.py            # artifact loading and enriched predictions
│   ├── evaluation.py         # metrics, threshold tuning, curves
│   ├── risk_scoring.py       # 0–100 risk index and bands
│   ├── explainability.py     # SHAP explanations and reason templates
│   ├── api/
│   │   └── main.py           # FastAPI application
│   ├── dashboard/
│   │   └── app.py            # Streamlit UI
│   ├── database/
│   │   └── db.py             # SQLite schema and repositories
│   └── tests/                # pytest suite (36 tests)
├── .streamlit/config.toml    # dark navy theme
├── pytest.ini
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Setup

### 1. Clone and create a virtual environment

```bash
cd Sentinel-AI
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Windows Git Bash / macOS / Linux
source .venv/Scripts/activate     # Windows
source .venv/bin/activate         # macOS / Linux
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> XGBoost, SHAP and scikit-learn all ship wheels for CPython 3.10–3.14 on Windows/macOS/Linux.
> If a wheel is unavailable for your platform, install a supported Python version (3.11 or 3.12
> is the safest choice) and recreate the environment.

### 3. Get the data

See [`dataset/README.md`](dataset/README.md), or use the tagged demo bootstrap for a quick check.

---

## Running the application

The dashboard talks to the API over HTTP, so start **two** processes from the repository root.

**Terminal 1 — API**

```bash
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

* Swagger UI: <http://127.0.0.1:8000/docs>
* Health: <http://127.0.0.1:8000/health>

**Terminal 2 — dashboard**

```bash
streamlit run src/dashboard/app.py
```

* Dashboard: <http://127.0.0.1:8501>

The sidebar shows a live API/model status indicator. If the API is offline the dashboard explains
how to start it rather than silently inventing data.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SENTINEL_API_URL` | `http://127.0.0.1:8000` | Dashboard → API base URL |
| `SENTINEL_MODELS_DIR` | `./models` | Artifact directory |
| `SENTINEL_DB_PATH` | `./database/sentinel.db` | SQLite file |
| `SENTINEL_MEDIUM_SCORE` | `31` | Start of the Medium band |
| `SENTINEL_HIGH_SCORE` | `71` | Start of the High band |
| `SENTINEL_RISK_SCORE_MODE` | `calibrated_odds` | or `probability` (score = 100·p) |

---

## Training the models

```bash
# PaySim, stratified 250k-row sample (default)
python -m src.train --data dataset/paysim.csv

# Larger sample, more fraud rows retained
python -m src.train --data dataset/paysim.csv --sample 600000 --max-fraud 6000

# Fast smoke test (smaller ensembles)
python -m src.train --data dataset/paysim.csv --quick

# Clearly-labelled synthetic demo
python -m src.train --synthetic --rows 25000
```

Useful flags: `--sample`, `--max-fraud`, `--test-size`, `--validation-size`, `--models`,
`--out`, `--no-db`, `--quick`.

**Outputs**

| File | Contents |
|---|---|
| `models/sentinel_model.joblib` | Feature pipeline + estimator + calibrator + threshold + metadata |
| `models/metrics.json` | Comparison table, test metrics, curves, SHAP importance |
| `models/DEMO_NOTICE.txt` | Present only for synthetic models |
| SQLite `model_runs` | One row per training run |

Training is deterministic (`random_state=42`) given the same data and environment.

---

## Development stages

The project was built in eight stages, each verifiable on its own:

1. **Requirements and plan** — dataset contract, metric strategy (recall-first), API surface,
   dashboard sections, and the leakage rules that all later code must respect.
2. **Data layer** — PaySim loader with schema validation, stratified splitting, and a
   transformer-based feature pipeline.
3. **Modelling** — four candidate models, SMOTE on training data only, `scale_pos_weight` for
   XGBoost, and product-aware threshold tuning.
4. **Calibration and risk scoring** — isotonic/Platt calibration on validation, mapped to a
   0–100 index with configurable bands.
5. **Explainability** — SHAP explainer selection, signed contributions, plain-language reasons,
   global importance.
6. **Backend** — FastAPI schemas, validation, error handling, persistence and analytics endpoints.
7. **Dashboard** — five-section Streamlit client that consumes only the API.
8. **Verification** — pytest suite (unit + API contract) plus an end-to-end run of training,
   inference, persistence and every dashboard page.

## Machine learning methodology

### 1. Feature engineering

Implemented as an sklearn transformer (`FraudFeatureEngineer`) that runs identically at training
and inference time — eliminating train/serve skew.

| Feature | Rationale |
|---|---|
| `amount_log` | Amounts are heavy-tailed |
| `error_balance_orig` = `old − amount − new` | Balance reconciliation gap (strong PaySim signal) |
| `error_balance_dest` = `new − old − amount` | Destination not credited |
| `orig_balance_zeroed` | Account-drain pattern |
| `dest_balance_unchanged` | Transfer that never lands |
| `amount_to_orig_balance`, `amount_to_dest_balance` | Relative transaction size |
| `amount_vs_type_median` | Amount versus the typical amount for its type |
| `step_hour`, `step_day` | Time-of-day / day behaviour |
| One-hot `type_*`, `is_transfer_or_cashout`, `is_large_amount` | Channel risk |
| `orig_balance_before`, `dest_balance_before` | Log-scaled account size |

`nameOrig` / `nameDest` are dropped (high-cardinality identifiers would let a model memorise
accounts), and `isFlaggedFraud` is excluded because it is PaySim's own fraud heuristic — using it
would leak label-like information.

### 2. Leakage prevention

1. **Split first** — stratified 20% test, then 20% of the remainder for validation
   (≈64% train / 16% validation / 20% test for PaySim).
2. **Fit transforms on train only** — imputer medians, per-type amount medians, scaler statistics.
3. **SMOTE only on the training matrix**, after preprocessing, never on validation/test.
4. **Threshold and calibration fitted on validation**; test is scored once.
5. **No target encoding** and no fraud-rate aggregates.

### 3. Class imbalance

PaySim's fraud rate is roughly 0.13%, so accuracy is meaningless on its own. Handling is
model-specific:

* Logistic Regression and Random Forest → **SMOTE** (`sampling_strategy=0.10`, i.e. fraud becomes
  10% of the majority class). Full 1:1 balancing would synthesise ~250k fake fraud rows and
  distort the decision boundary.
* XGBoost → `scale_pos_weight = negatives / positives`.
* A second XGBoost variant trained with SMOTE is compared, so the trade-off is measured rather
  than assumed.

### 4. Model comparison and selection

All four models are trained on the same split and scored on the **validation** split:

accuracy · precision · recall · F1 · ROC-AUC · PR-AUC · confusion matrix · tuned threshold.

Selection maximises **F2** (recall weighted twice as heavily as precision — missing fraud is
costlier than a review), breaking ties on PR-AUC. The test split is then used once to report the
selected model's final numbers, including ROC and precision–recall curves.

### 5. Probability calibration

SMOTE and `scale_pos_weight` distort probabilities. After selection, isotonic regression (or
Platt scaling when positives are scarce) is fitted on validation predictions, and the Brier score
before/after is reported in `metrics.json` and the dashboard. Calibration is what makes the risk
index meaningful.

### 6. Anomaly detection

An Isolation Forest is trained unsupervised on the training features and evaluated as a standalone
ranker on the test split. Its normalised score (0–1, higher = stranger) is stored with each
prediction as a supporting signal. It never drives the primary decision.

---

## Risk scoring engine

```
score = 100 · sigmoid( (logit(p) − logit(p_threshold)) / temperature )
```

* `p` is the **calibrated** fraud probability.
* `p_threshold` is the tuned validation threshold, so **score 50 = the decision boundary**.
* The mapping is strictly increasing, so the ranking is preserved.
* Set `SENTINEL_RISK_SCORE_MODE=probability` to use the plain `100·p` mapping instead.

| Score | Band | Meaning |
|---|---|---|
| 0–30 | **Low** | Behave normally |
| 31–70 | **Medium** | Worth a look |
| 71–100 | **High** | Queue for review |

Bands are configurable (`RiskPolicy`, environment variables), and the raw and calibrated
probabilities are stored alongside the score for auditability.

---

## Explainable AI

`ExplanationService` picks the right SHAP explainer for the active model (TreeExplainer for tree
ensembles, LinearExplainer for logistic regression, KernelExplainer as a fallback) and produces:

* **Per-transaction contributions** — signed SHAP values, top 6, stored in SQLite.
* **Human-readable reasons** — e.g. *"The transaction emptied the origin account, a pattern common
  in account-drain fraud."*
* **Global importance** — mean |SHAP| over a held-out sample, written to `metrics.json`.

SHAP values describe **model behaviour**, not criminal activity. The dashboard repeats this
disclaimer wherever explanations appear.

---

## API reference

Base URL: `http://127.0.0.1:8000` · Interactive docs: `/docs`

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service, model and database status |
| `POST` | `/predict` | Score one transaction and persist it |
| `GET` | `/transactions` | Paginated history (`limit`, `offset`, `risk_level`, `flagged_only`, `search`, `min_score`) |
| `GET` | `/analytics` | KPIs, distributions, timeline, recent decisions |
| `GET` | `/model-performance` | Comparison, test metrics, curves, confusion matrix, SHAP importance |
| `GET` | `/model-info` | Active artifact metadata and risk policy |

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "step": 412,
        "type": "TRANSFER",
        "amount": 250000,
        "oldbalanceOrg": 250000,
        "newbalanceOrig": 0,
        "oldbalanceDest": 0,
        "newbalanceDest": 0,
        "nameOrig": "C1234567890",
        "nameDest": "M987654321"
      }'
```

```json
{
  "prediction": 1,
  "prediction_label": "Fraudulent",
  "probability": 0.97,
  "calibrated_probability": 0.94,
  "risk_score": 92.3,
  "risk_level": "High",
  "confidence": "high",
  "decision_threshold": 0.42,
  "reasons": ["The transaction emptied the origin account, a pattern common in account-drain fraud."],
  "explanation": [
    {"feature": "orig_balance_zeroed", "label": "origin account emptied by this transaction",
     "value": 1.0, "contribution": 0.81, "direction": "increases_risk"}
  ],
  "anomaly_score": 0.78,
  "is_anomaly": true,
  "model_name": "XGBoost (scale_pos_weight)",
  "model_version": "xgboost-scale-pos-weight-20260101T000000Z",
  "dataset_tag": "PAYSIM",
  "latency_ms": 4.2,
  "transaction_id": 17
}
```

Values above illustrate the response shape; run the API to see real output for your model.
Validation failures return `422`; a missing model returns `503` with training instructions.

---

## Database

SQLite (`database/sentinel.db`, WAL mode), created automatically on API startup.

**`transactions`** — one row per prediction: inputs, prediction, raw and calibrated probability,
risk score and band, confidence, threshold, anomaly score, model name/version, dataset tag,
latency, timestamp, reasons and explanation JSON. Account identifiers are stored as
`acct_<sha256-prefix>`; no raw account numbers or personal data are persisted.

**`model_runs`** — one row per training run: model name/version, dataset tag and row count,
threshold, full metrics JSON, confusion matrix, feature list, notes.

---

## Dashboard

`streamlit run src/dashboard/app.py` — dark navy/black theme, sidebar navigation, live API status.

| Section | Contents |
|---|---|
| **Overview** | Transactions analysed, fraud detected, detection rate, high-risk count, average risk, volume, flagged value, activity timeline, risk distribution, per-channel flags, recent decisions |
| **Transaction Analysis** | Validated form with presets, custom risk gauge, verdict card, calibrated probability, anomaly score, SHAP contribution chart, plain-language reasons |
| **Fraud Monitoring** | Risk-level filter, search, flagged-only toggle, paginated table with progress bars, CSV export, per-transaction explanation drill-down |
| **Model Performance** | Recall/precision/F1/ROC-AUC/PR-AUC cards, model comparison table and chart, confusion matrix heatmap, ROC and PR curves, isolation-forest panel, calibration (Brier) |
| **Explainable AI** | Global SHAP feature importance, explanation of any stored prediction, guidance on interpreting SHAP |

All data is fetched from the FastAPI service — the dashboard contains no ML logic of its own.

---

## Tests

```bash
pytest -q
```

36 tests, ~12 s:

| File | Covers |
|---|---|
| `test_preprocessing.py` | PaySim loading, schema validation, stratified sampling, loud failure when the dataset is missing |
| `test_risk_scoring.py` | Bounds, monotonicity, band boundaries, configurable policy |
| `test_feature_engineering.py` | Feature contract, balance signals, unseen types, train-only medians, split integrity |
| `test_database.py` | Insert/list/filter/search, analytics, account masking, model-run round-trip |
| `test_predict.py` | Artifact loading, complete prediction payload, risk consistency, batch + missing columns |
| `test_api.py` | Health, prediction + persistence, validation errors, filters, analytics, performance |

The API tests build a real (small) model artifact and score real requests through the service.

---

## On metrics and honesty

This repository deliberately ships **no performance numbers in the README**. Fraud-detection
numbers are meaningless without stating the dataset, split, threshold and base rate, and copying
figures from a different environment would be misleading.

Numbers are produced by your own run and written to `models/metrics.json` and the dashboard:

* comparison metrics are on the **validation** split (used for selection),
* final metrics are on the **test** split, scored once,
* synthetic-demo runs are labelled `SYNTHETIC_DEMO` everywhere and never presented as PaySim results.

---

## Limitations

* **Simulation, not reality.** PaySim is synthetic. Real fraud is adversarial, drifts, and carries
  far richer context (device, merchant, geography, velocity).
* **No account-level history.** Features are transaction-local; production systems add
  time-windowed aggregates computed strictly from the past.
* **Labels are simulator labels**, so a high score reflects PaySim's generative rules.
* **Not a compliance system.** No audit trail, authentication, rate limiting or PII controls
  beyond masking; do not deploy on real customer data.
* **Single-node SQLite** suits a prototype, not concurrent production traffic.
* **Explanations are correlational.** SHAP explains the model, not causality, and never proves fraud.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Dataset not found at dataset/paysim.csv` | Download PaySim (see `dataset/README.md`) or run `python scripts/bootstrap_demo.py` |
| API returns `503 No trained model is loaded` | Train first, then restart Uvicorn |
| Dashboard says *API offline* | Start `uvicorn src.api.main:app --port 8000`; check `SENTINEL_API_URL` |
| `Address already in use` | Use `--port 8001` for the API and set `SENTINEL_API_URL` accordingly |
| PowerShell blocks activation | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| XGBoost/SHAP wheel not found | Use Python 3.11/3.12 and reinstall requirements |
| `database is locked` | Stop duplicate API workers; SQLite allows one writer |
| Model file very large | `joblib.dump(..., compress=3)` is already used; reduce trees or `--quick` |

---

## Credits

* Dataset: **PaySim** — E. A. Lopez-Rojas, A. Elmir, S. Axelsson (2016),
  <https://www.kaggle.com/datasets/ealaxi/paysim1>
* Built with scikit-learn, XGBoost, imbalanced-learn, SHAP, FastAPI, Streamlit and Plotly.

Built as a B.Tech CSE portfolio project to demonstrate applied machine learning, explainable AI,
backend engineering and product-grade UI work.
