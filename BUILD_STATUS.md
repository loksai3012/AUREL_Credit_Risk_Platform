# AUREL Build Status

## Scope and assumptions

AUREL is being built as a local, demo-first Home Credit default-risk platform:

- Synthetic data is the default and works without Kaggle credentials or files.
- Kaggle mode uses the Home Credit application files and available auxiliary CSVs.
- DuckDB and Parquet are used for on-disk tabular processing; source tables are handled one at a time.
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
| 3. Modeling | Bounded training, held-out evaluation, persisted model and metadata | Pending | Pending |
| 4. Product | Prediction API and local dashboard | Pending | Pending |
| 5. Delivery | Tests, container/dev instructions, end-to-end verification | Pending | Pending |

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
