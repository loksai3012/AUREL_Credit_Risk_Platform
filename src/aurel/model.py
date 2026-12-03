"""Bounded model training, honest holdout evaluation, and inference helpers."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from aurel.config import get_settings
from aurel.data import generate_synthetic_data

_NUMERIC_FEATURES = (
    "AGE_YEARS",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "CREDIT_TERM_YEARS",
    "EXT_SOURCE_SCORE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EMPLOYMENT_YEARS",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "REGION_RATING",
    "REGION_RATING_CLIENT",
    "CREDIT_INCOME_RATIO",
    "PAYMENT_INCOME_RATIO",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "bureau_row_count",
    "bureau_amt_credit_sum_mean",
    "bureau_amt_credit_sum_debt_mean",
    "bureau_days_credit_mean",
    "bureau_balance_row_count",
    "bureau_balance_months_balance_mean",
    "bureau_balance_status_mean",
    "previous_application_row_count",
    "previous_application_amt_application_mean",
    "previous_application_amt_credit_mean",
    "previous_application_days_decision_mean",
    "POS_CASH_balance_row_count",
    "POS_CASH_balance_months_balance_mean",
    "POS_CASH_balance_sk_dpd_mean",
    "POS_CASH_balance_sk_dpd_def_mean",
    "installments_payments_row_count",
    "installments_payments_amt_instalment_mean",
    "installments_payments_amt_payment_mean",
    "installments_payments_days_entry_payment_mean",
    "credit_card_balance_row_count",
    "credit_card_balance_amt_balance_mean",
    "credit_card_balance_amt_credit_limit_actual_mean",
    "credit_card_balance_sk_dpd_mean",
)
_CATEGORICAL_FEATURES = (
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
)


def _literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _training_path() -> Path:
    settings = get_settings()
    if settings.data_mode == "synthetic":
        path = settings.data_dir / "processed" / "demo_train.parquet"
        if not path.is_file():
            generate_synthetic_data(
                path, rows=2500, seed=settings.random_seed, threads=settings.max_threads
            )
        return path
    path = settings.data_dir / "processed" / "application_train_features.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Prepared Kaggle features not found at {path}; run `aurel data prepare` first."
        )
    return path


def _load_training_frame(path: Path, threads: int) -> tuple[pd.DataFrame, list[str], list[str]]:
    connection = duckdb.connect()
    connection.execute(f"SET threads = {threads}")
    connection.execute("SET memory_limit = '2GB'")
    temp_dir = path.parent / "duckdb_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    connection.execute(f"SET temp_directory = {_literal(temp_dir)}")
    try:
        description = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet({_literal(path)})"
        ).fetchall()
        available = {str(column[0]) for column in description}
        if "TARGET" not in available:
            raise ValueError(f"Training Parquet is missing TARGET: {path}")
        numeric = [name for name in _NUMERIC_FEATURES if name in available]
        categorical = [name for name in _CATEGORICAL_FEATURES if name in available]
        if not numeric and not categorical:
            raise ValueError("No supported model features found in training data")
        projections = [
            f"TRY_CAST({_identifier(name)} AS DOUBLE) AS {_identifier(name)}"
            for name in numeric
        ]
        projections.extend(
            f"CAST({_identifier(name)} AS VARCHAR) AS {_identifier(name)}"
            for name in categorical
        )
        projections.append('TRY_CAST("TARGET" AS INTEGER) AS "TARGET"')
        frame = connection.execute(
            f"SELECT {', '.join(projections)} FROM read_parquet({_literal(path)})"
        ).fetchdf()
    finally:
        connection.close()
    if frame.empty:
        raise ValueError(f"Training dataset is empty: {path}")
    frame = frame.dropna(subset=["TARGET"])
    frame["TARGET"] = frame["TARGET"].astype(int)
    return frame, numeric, categorical


def _build_pipeline(numeric: list[str], categorical: list[str]) -> Pipeline:
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        numeric_pipeline = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=5,
                        max_categories=20,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    preprocessing = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocess", preprocessing),
            ("classifier", LogisticRegression(max_iter=500, solver="lbfgs")),
        ]
    )


def train_model(
    training_path: Path | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a two-value C search, evaluate on a held-out split, persist artifacts."""
    settings = get_settings()
    training_path = (training_path or _training_path()).resolve()
    artifact_dir = (artifact_dir or settings.artifact_dir).resolve()
    if not training_path.is_file():
        raise FileNotFoundError(f"Training dataset does not exist: {training_path}")

    frame, numeric, categorical = _load_training_frame(training_path, settings.max_threads)
    targets = frame.pop("TARGET")
    counts = targets.value_counts()
    if set(counts.index) != {0, 1} or int(counts.min()) < 10:
        raise ValueError(
            "Training requires at least 10 examples of each TARGET class; "
            f"found {counts.to_dict()}"
        )
    features = frame
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=settings.random_seed,
        stratify=targets,
    )
    pipeline = _build_pipeline(numeric, categorical)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"classifier__C": [0.1, 1.0]},
        scoring="roc_auc",
        cv=3,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    with threadpool_limits(limits=settings.max_threads):
        search.fit(x_train, y_train)
        probabilities = search.best_estimator_.predict_proba(x_test)[:, 1]
    predicted = (probabilities >= 0.5).astype(int)
    review_flagged = (probabilities >= 0.25).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "accuracy_at_0_5": float(accuracy_score(y_test, predicted)),
        "precision_at_0_5": float(precision_score(y_test, predicted, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_test, predicted, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_test, predicted, zero_division=0)),
        "precision_at_0_25": float(
            precision_score(y_test, review_flagged, zero_division=0)
        ),
        "recall_at_0_25": float(recall_score(y_test, review_flagged, zero_division=0)),
        "f1_at_0_25": float(f1_score(y_test, review_flagged, zero_division=0)),
        "test_default_rate": float(y_test.mean()),
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    metadata_path = artifact_dir / "model_metadata.json"
    temporary_model = artifact_dir / "model.joblib.tmp"
    temporary_metadata = artifact_dir / "model_metadata.json.tmp"
    metadata = {
        "created_at": datetime.now(UTC).isoformat(),
        "data_mode": settings.data_mode,
        "training_data": str(training_path),
        "rows_total": int(len(frame)),
        "rows_train": int(len(x_train)),
        "rows_test": int(len(x_test)),
        "target_counts": {str(key): int(value) for key, value in counts.items()},
        "numeric_features": numeric,
        "categorical_features": categorical,
        "best_params": search.best_params_,
        "cross_validation_roc_auc": float(search.best_score_),
        "metrics": metrics,
        "decision_threshold": 0.5,
        "max_threads": settings.max_threads,
        "random_seed": settings.random_seed,
        "sklearn_version": sklearn.__version__,
    }
    try:
        joblib.dump(search.best_estimator_, temporary_model)
        with temporary_metadata.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary_model, model_path)
        os.replace(temporary_metadata, metadata_path)
    finally:
        temporary_model.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
    return {"model_path": str(model_path), "metadata_path": str(metadata_path), **metadata}


def load_model_bundle(artifact_dir: Path | None = None) -> tuple[Pipeline, dict[str, Any]]:
    """Load persisted trusted local model artifacts, with explicit missing errors."""
    settings = get_settings()
    artifact_dir = (artifact_dir or settings.artifact_dir).resolve()
    model_path = artifact_dir / "model.joblib"
    metadata_path = artifact_dir / "model_metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found in {artifact_dir}; run `aurel train` first."
        )
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    return joblib.load(model_path), metadata


def score_applicants(
    applicants: list[dict[str, Any]],
    artifact_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return default probabilities and ordinal risk bands for applicant records."""
    if not applicants:
        raise ValueError("At least one applicant is required")
    model, metadata = load_model_bundle(artifact_dir)
    numeric = metadata["numeric_features"]
    categorical = metadata["categorical_features"]
    feature_columns = numeric + categorical
    valid_columns = set(feature_columns)
    normalized_records: list[dict[str, Any]] = []
    for index, applicant in enumerate(applicants):
        unknown = set(applicant) - valid_columns
        if unknown:
            raise ValueError(f"Applicant {index} contains unsupported fields: {sorted(unknown)}")
        if not any(value is not None for value in applicant.values()):
            raise ValueError(f"Applicant {index} must include at least one non-empty feature")
        normalized: dict[str, Any] = {}
        for key in numeric:
            value = applicant.get(key)
            if value is None:
                normalized[key] = float("nan")
            else:
                try:
                    number = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Applicant {index} field {key} must be numeric") from exc
                if not math.isfinite(number):
                    raise ValueError(f"Applicant {index} field {key} must be finite")
                normalized[key] = number
        for key in categorical:
            value = applicant.get(key)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"Applicant {index} field {key} must be text")
            normalized[key] = value
        normalized_records.append(normalized)
    frame = pd.DataFrame(normalized_records, columns=feature_columns)
    with threadpool_limits(limits=get_settings().max_threads):
        probabilities = model.predict_proba(frame)[:, 1]
    scores = []
    for probability in probabilities:
        risk = float(probability)
        band = "high" if risk >= 0.5 else "medium" if risk >= 0.25 else "low"
        scores.append(
            {
                "default_probability": risk,
                "default_probability_percent": round(risk * 100, 2),
                "risk_band": band,
            }
        )
    return scores
