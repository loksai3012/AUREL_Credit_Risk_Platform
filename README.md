# AUREL Credit Risk Platform

A local, demo-first Home Credit default-risk platform. It generates synthetic
demo data by default, prepares configured Kaggle data with DuckDB and Parquet,
trains a small bounded model, and exposes risk scoring through an API and
dashboard.

> **Use limitation:** AUREL is an engineering demo. It is not validated for
> credit decisions, does not establish fairness or regulatory compliance, and
> must not be used to approve or deny real applicants.

## Requirements

- Python 3.11 or newer
- Four CPU threads or fewer by default
- Internet access for the initial Python dependency installation
- Kaggle Home Credit files only if using Kaggle mode

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
aurel data status
```

The default `AUREL_DATA_MODE=synthetic` does not require credentials or external
data. Generate its Parquet dataset and inspect data readiness with:

```bash
aurel data generate --rows 2500
aurel data status
aurel train
```

For Kaggle, copy `application_train.csv` plus any available supported auxiliary
CSVs into `data/raw`, set `AUREL_DATA_MODE=kaggle`, then run:

```bash
aurel data prepare
```

Preparation converts source CSVs one at a time to Parquet, aggregates supported
auxiliary tables in DuckDB, and writes model-ready train/test feature Parquet.
Training performs a two-candidate logistic-regression search with a stratified
held-out evaluation and writes the model and metrics under `artifacts/`.
Scoring probabilities and risk bands are demo outputs, not calibrated lending
decisions; validate representativeness, calibration, fairness, and thresholds
before any real-world use.
See [BUILD_STATUS.md](BUILD_STATUS.md) for staged implementation and verified
evidence.
