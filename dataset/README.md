# Dataset

Sentinel AI is built for the **PaySim** synthetic financial transaction dataset.

## Get the data

1. Open <https://www.kaggle.com/datasets/ealaxi/paysim1> (free Kaggle account required).
2. Download and extract the archive. The CSV is named
   `PS_20174392719_1491204439457_log.csv` (~470 MB, ~6.36 million rows).
3. Rename it to `paysim.csv` and place it in this folder:

```
dataset/
└── paysim.csv
```

Alternatively, with the Kaggle CLI configured:

```bash
kaggle datasets download -d ealaxi/paysim1 -p dataset --unzip
mv dataset/PS_20174392719_1491204439457_log.csv dataset/paysim.csv
```

The CSV itself is git-ignored and is never committed.

## Expected schema

| Column | Type | Meaning |
|---|---|---|
| `step` | int | 1 step = 1 hour of simulated time (744 steps ≈ 31 days) |
| `type` | str | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` |
| `amount` | float | Transaction amount |
| `nameOrig` | str | Origin account (dropped during feature engineering) |
| `oldbalanceOrg` | float | Origin balance before |
| `newbalanceOrig` | float | Origin balance after |
| `nameDest` | str | Destination account (dropped during feature engineering) |
| `oldbalanceDest` | float | Destination balance before |
| `newbalanceDest` | float | Destination balance after |
| `isFraud` | 0/1 | **Target** – 1 = fraudulent |
| `isFlaggedFraud` | 0/1 | PaySim's own naive flag (not used as a feature) |

PaySim fraud only occurs on `TRANSFER` and `CASH_OUT`, and the dataset has **no
missing values** – the imputation step exists to make live API input robust.

## If the dataset is missing

Training fails with an explicit message and a link to the download page. Sentinel
AI **never** silently substitutes random data for PaySim.

For a quick end-to-end check of the software (not of model quality) you can run:

```bash
python scripts/bootstrap_demo.py
```

That trains on generated demo data and tags every artifact `SYNTHETIC_DEMO`. The
dashboard shows a warning banner whenever such a model is active. Its metrics are
not PaySim results and must not be reported as such.
