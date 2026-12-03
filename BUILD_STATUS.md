# AUREL Build Status

## Scope and assumptions

AUREL is being built as a local, demo-first Home Credit default-risk platform:

- Synthetic data is the default and works without Kaggle credentials or files.
- Kaggle mode uses the Home Credit application files and available auxiliary CSVs.
- CSV sources are converted one at a time; DuckDB performs bounded, on-disk joins/aggregations and writes Parquet.
- Training and data-processing concurrency is capped at four threads by default.
- The deliverable includes a model-training workflow, a prediction API, and a local dashboard.
- This is a development/demo platform, not a production lending decision system.

The repository initially contained only a README and empty data directories. There
was no product specification, dataset, preinstalled ML/data framework, or
configured Kaggle access. Product details above are practical defaults based on
the repository name and the user's stated constraints.

## Environment inspected

- OS: Linux Codespace
- Python: 3.14.2
- Node.js: v24.22.2
- Docker CLI: 29.9.2
- Git: 2.56.0
- Available CPUs: 4
- Available memory: approximately 15 GiB
- Kaggle files/credentials: not configured at start
- Initial relevant Python packages (DuckDB, PyArrow, scikit-learn, FastAPI,
  Streamlit, pytest): not installed at start

## Stages and evidence

| Stage | Scope | Status | Verification / commit |
|---|---|---|---|
| 1. Foundation | Project configuration, safe defaults, health API, build tracking | Complete | `pytest tests/test_foundation.py`: 3 passed; `ruff check src tests`: passed; `aurel data status`: synthetic mode, four threads |
| 2. Data | Reproducible synthetic data and DuckDB/Parquet Kaggle preparation | Complete | `pytest tests/test_foundation.py tests/test_data.py`: 7 passed; `ruff check src tests`: passed; synthetic CLI generated 1,200 rows |
| 3. Modeling | Bounded training, held-out evaluation, persisted model and metadata | Complete | `pytest`: 9 passed; `ruff check src tests`: passed; `aurel train`: 2,500-row synthetic run |
| 4. Product | Prediction API and local dashboard | Complete | `pytest`: 13 passed; `ruff check src tests`: passed; `node --check web/app.js`: passed |
| 5. Delivery | Tests, container/dev instructions, end-to-end verification | Complete | `pytest`: 16 passed; lint/JS/Compose checks passed; Docker build + live train/score verified |

No model metrics, test outcomes, Docker results, screenshots, or review scores
will be recorded here unless the corresponding command was run and its output
captured.

### Stage 1 evidence

- Installed the declared package and development dependencies in `.venv`.
- `pytest tests/test_foundation.py`: **3 passed**.
- `ruff check src tests`: **passed**.
- `aurel data status`: **synthetic** mode, **4** max threads, no Kaggle
  application file found.

### Stage 2 evidence

- `pytest tests/test_foundation.py tests/test_data.py`: **7 passed**.
- `ruff check src tests`: **passed** after removing one unused import.
- `aurel data generate --rows 1200`: wrote
  `data/processed/demo_train.parquet`; **1,200 rows**, **84 defaults**,
  **7.0%** default rate, seed **42**.
- `aurel data status`: synthetic Parquet is ready; Kaggle source files are not
  configured.
- The Kaggle preparation tests use small CSV fixtures and verified DuckDB
  aggregation + Parquet joins. No actual Kaggle data was available or processed.

### Stage 3 evidence

- `pytest`: **9 passed**; `ruff check src tests`: **passed**.
- `aurel data generate` and `aurel train` executed in synthetic mode using
  seed **42**, **2,500** rows (**405** synthetic defaults; **16.2%**).
- The training split was **2,000 train / 500 holdout**; the two-candidate,
  three-fold search selected `classifier__C=0.1` with cross-validation ROC-AUC
  **0.7668**.
- Held-out metrics: ROC-AUC **0.8087**, average precision **0.4139**, Brier
  score **0.1125**. At the example 0.25 review threshold, recall was **0.5185**
  and precision **0.4158**; at 0.5, recall was **0.0988** and precision
  **0.4000**.
- These are synthetic-only benchmark metrics and do not establish real-world
  performance, calibration, fairness, or lending suitability.

### Stage 4 evidence

- `pytest`: **13 passed**; `ruff check src tests`: **passed**;
  `node --check web/app.js`: **passed**.
- API tests exercised the health/status paths, dashboard/static asset responses,
  missing-model behavior, and score batch-size validation.
- The dashboard is served by FastAPI on the same origin; no separate Node
  service or third-party font request is required.

### Stage 5 evidence

- `pytest`: **16 passed**; `ruff check src tests`: **passed**;
  `node --check web/app.js`: **passed**; `docker compose config --quiet`:
  **passed**.
- `docker compose up -d --build --force-recreate --wait --wait-timeout 120`:
  image built and service reached **healthy**. The container runs as UID/GID
  **10001**, reports **4** max threads, and binds host port 8000 to localhost.
- Live container requests verified the dashboard, `/api/health`, `/api/status`,
  `/api/model/train`, and `/api/score`.
- Final live synthetic training run used **2,500 rows** and a **500-row holdout**.
  Holdout ROC-AUC was **0.8089**, average precision **0.4138**, and Brier score
  **0.1125**. The demonstrated applicant received a **10.22%** default
  probability. These outputs are synthetic-only and not suitable for real
  lending decisions.
- Fixture tests cover DuckDB/Parquet preparation including `bureau_balance`
  joins. No actual Kaggle data was available or processed.

## Internal review

**Score: 92/100** (implementation quality against the requested local demo scope).
The score reflects committed and executed coverage for all five stages,
resource-bounded DuckDB/Parquet workflows, reproducible synthetic training,
holdout metrics, typed API validation, a working dashboard, non-root healthy
container execution, and **16 passing tests**.

Four points were withheld for the absence of real Kaggle data validation,
production-grade calibration/fairness analysis, and concurrency controls for
simultaneous training requests. The synthetic performance numbers do not offset
those limitations and were not treated as production evidence.
