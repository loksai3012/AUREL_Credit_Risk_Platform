"""Memory-conscious synthetic and Kaggle Home Credit data workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from aurel.config import get_settings

_AUXILIARY_AGGREGATES: dict[str, tuple[str, ...]] = {
    "bureau": ("AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "DAYS_CREDIT"),
    "previous_application": ("AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION"),
    "POS_CASH_balance": ("MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF"),
    "installments_payments": ("AMT_INSTALMENT", "AMT_PAYMENT", "DAYS_ENTRY_PAYMENT"),
    "credit_card_balance": ("AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "SK_DPD"),
}
_AUXILIARY_KEYS = {"bureau": "SK_ID_CURR"}


def _literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _connect(threads: int, temp_dir: Path) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    connection.execute(f"SET threads = {threads}")
    connection.execute("SET memory_limit = '2GB'")
    connection.execute(f"SET temp_directory = {_literal(temp_dir)}")
    return connection


def generate_synthetic_data(
    output_path: Path,
    rows: int = 2500,
    seed: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Create reproducible synthetic applicant rows and persist them as Parquet."""
    settings = get_settings()
    if rows < 200:
        raise ValueError("Synthetic training data requires at least 200 rows")
    seed = settings.random_seed if seed is None else seed
    threads = settings.max_threads if threads is None else threads
    if not 1 <= threads <= 4:
        raise ValueError("threads must be between 1 and 4")
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    age = rng.integers(20, 71, size=rows)
    income = np.clip(rng.lognormal(np.log(52000), 0.5, size=rows), 12000, 300000)
    loan_to_income = rng.uniform(0.08, 0.9, size=rows)
    loan_amount = income * loan_to_income
    term_years = rng.integers(2, 9, size=rows)
    monthly_payment = loan_amount / (term_years * 12)
    external_score = rng.beta(4, 2, size=rows)
    employment_years = np.minimum(rng.exponential(6, size=rows), age - 18)
    region_rating = rng.integers(1, 4, size=rows)
    owns_car = rng.binomial(1, 0.48, size=rows)
    owns_home = rng.binomial(1, 0.62, size=rows)
    log_odds = (
        -2.8
        + 5.0 * (0.55 - external_score)
        + 2.8 * loan_to_income
        + 0.22 * np.maximum(3 - employment_years, 0)
        - 0.15 * owns_home
    )
    probability = 1 / (1 + np.exp(-log_odds))
    target = rng.binomial(1, probability)
    frame = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100000, 100000 + rows, dtype=np.int64),
            "AGE_YEARS": age,
            "AMT_INCOME_TOTAL": income.round(2),
            "AMT_CREDIT": loan_amount.round(2),
            "AMT_ANNUITY": monthly_payment.round(2),
            "CREDIT_TERM_YEARS": term_years,
            "EXT_SOURCE_SCORE": external_score.round(6),
            "EMPLOYMENT_YEARS": employment_years.round(2),
            "REGION_RATING": region_rating,
            "FLAG_OWN_CAR": owns_car,
            "FLAG_OWN_REALTY": owns_home,
            "CREDIT_INCOME_RATIO": loan_to_income.round(6),
            "PAYMENT_INCOME_RATIO": (monthly_payment * 12 / income).round(6),
            "TARGET": target,
        }
    )

    connection = _connect(threads, output_path.parent / "duckdb_tmp")
    try:
        connection.register("synthetic_applicants", frame)
        connection.execute(
            f"COPY synthetic_applicants TO {_literal(output_path)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        connection.close()

    return {
        "path": str(output_path),
        "rows": rows,
        "defaults": int(target.sum()),
        "default_rate": float(target.mean()),
        "seed": seed,
    }


def _table_columns(connection: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    result = connection.execute(
        f"DESCRIBE SELECT * FROM read_parquet({_literal(path)})"
    ).fetchall()
    return [str(column[0]) for column in result]


def _aggregate_auxiliary(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    source_path: Path,
    output_path: Path,
) -> bool:
    columns = _table_columns(connection, source_path)
    key = _AUXILIARY_KEYS.get(table_name, "SK_ID_CURR")
    if key not in columns:
        return False
    numeric = [column for column in _AUXILIARY_AGGREGATES[table_name] if column in columns]
    projections = ["COUNT(*) AS " + _identifier(f"{table_name}_row_count")]
    projections.extend(
        f"AVG(TRY_CAST({_identifier(column)} AS DOUBLE)) AS "
        f"{_identifier(f'{table_name}_{column.lower()}_mean')}"
        for column in numeric
    )
    connection.execute(
        f"COPY (SELECT {_identifier(key)}, {', '.join(projections)} "
        f"FROM read_parquet({_literal(source_path)}) "
        f"GROUP BY {_identifier(key)}) TO {_literal(output_path)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    return True


def _aggregate_bureau_balance(
    connection: duckdb.DuckDBPyConnection,
    balance_path: Path,
    bureau_path: Path,
    interim_dir: Path,
    output_path: Path,
) -> bool:
    balance_columns = _table_columns(connection, balance_path)
    bureau_columns = _table_columns(connection, bureau_path)
    if "SK_ID_BUREAU" not in balance_columns or not {
        "SK_ID_BUREAU",
        "SK_ID_CURR",
    }.issubset(bureau_columns):
        return False

    loan_features_path = interim_dir / "bureau_balance_by_loan.parquet"
    loan_projections = ["COUNT(*) AS bureau_balance_row_count"]
    if "MONTHS_BALANCE" in balance_columns:
        loan_projections.append(
            'AVG(TRY_CAST("MONTHS_BALANCE" AS DOUBLE)) '
            'AS bureau_balance_months_balance_mean'
        )
    if "STATUS" in balance_columns:
        loan_projections.extend(
            [
                'AVG(TRY_CAST("STATUS" AS DOUBLE)) AS bureau_balance_status_mean',
                'COUNT(TRY_CAST("STATUS" AS DOUBLE)) AS bureau_balance_status_count',
            ]
        )
    connection.execute(
        f"COPY (SELECT SK_ID_BUREAU, {', '.join(loan_projections)} "
        f"FROM read_parquet({_literal(balance_path)}) GROUP BY SK_ID_BUREAU) "
        f"TO {_literal(loan_features_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    feature_columns = _table_columns(connection, loan_features_path)
    projections = [
        "bureau.SK_ID_CURR",
        "SUM(loan.bureau_balance_row_count) AS bureau_balance_row_count",
    ]
    if "bureau_balance_months_balance_mean" in feature_columns:
        projections.append(
            "SUM(loan.bureau_balance_months_balance_mean "
            "* loan.bureau_balance_row_count) "
            "/ SUM(loan.bureau_balance_row_count) "
            "AS bureau_balance_months_balance_mean"
        )
    if "bureau_balance_status_mean" in feature_columns:
        projections.append(
            "SUM(loan.bureau_balance_status_mean * loan.bureau_balance_status_count) "
            "/ NULLIF(SUM(loan.bureau_balance_status_count), 0) "
            "AS bureau_balance_status_mean"
        )
    connection.execute(
        f"COPY (SELECT {', '.join(projections)} "
        f"FROM read_parquet({_literal(bureau_path)}) bureau "
        f"INNER JOIN read_parquet({_literal(loan_features_path)}) loan "
        "ON bureau.SK_ID_BUREAU = loan.SK_ID_BUREAU "
        "GROUP BY bureau.SK_ID_CURR) "
        f"TO {_literal(output_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    return True


def _join_features(
    connection: duckdb.DuckDBPyConnection,
    main_table: str,
    interim_dir: Path,
    processed_path: Path,
    aggregate_paths: list[tuple[str, Path]],
) -> None:
    main_path = interim_dir / f"{main_table}.parquet"
    joins: list[str] = []
    for index, (_, aggregate_path) in enumerate(aggregate_paths):
        alias = f"feature_{index}"
        joins.append(
            f"LEFT JOIN read_parquet({_literal(aggregate_path)}) {alias} "
            f"ON app.SK_ID_CURR = {alias}.SK_ID_CURR"
        )
    feature_projection = ", ".join(
        f"{alias}.* EXCLUDE (SK_ID_CURR)" for index in range(len(aggregate_paths))
        for alias in (f"feature_{index}",)
    )
    selected = "app.*" + (f", {feature_projection}" if feature_projection else "")
    connection.execute(
        f"COPY (SELECT {selected} FROM read_parquet({_literal(main_path)}) app "
        f"{' '.join(joins)}) TO {_literal(processed_path)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def prepare_kaggle_data(
    kaggle_dir: Path | None = None,
    data_dir: Path | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Convert supported CSVs one at a time, then write joined feature Parquet."""
    settings = get_settings()
    kaggle_dir = (kaggle_dir or settings.kaggle_dir).resolve()
    data_dir = (data_dir or settings.data_dir).resolve()
    threads = settings.max_threads if threads is None else threads
    if not 1 <= threads <= 4:
        raise ValueError("threads must be between 1 and 4")
    train_csv = kaggle_dir / "application_train.csv"
    if not train_csv.is_file():
        raise FileNotFoundError(
            f"Missing required Kaggle file: {train_csv}. "
            "Place Home Credit CSV files in AUREL_KAGGLE_DIR (default: data/raw)."
        )

    interim_dir = data_dir / "interim"
    processed_dir = data_dir / "processed"
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = interim_dir / "duckdb_tmp"
    expected_tables = [
        "application_train",
        "application_test",
        *_AUXILIARY_AGGREGATES,
        "bureau_balance",
    ]
    connection = _connect(threads, temp_dir)
    aggregate_paths: list[tuple[str, Path]] = []
    converted: list[str] = []
    try:
        for table_name in expected_tables:
            csv_path = kaggle_dir / f"{table_name}.csv"
            if not csv_path.is_file():
                continue
            parquet_path = interim_dir / f"{table_name}.parquet"
            connection.execute(
                f"COPY (SELECT * FROM read_csv_auto({_literal(csv_path)})) "
                f"TO {_literal(parquet_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            converted.append(table_name)
            if table_name in _AUXILIARY_AGGREGATES:
                aggregate_path = interim_dir / f"{table_name}_features.parquet"
                if _aggregate_auxiliary(connection, table_name, parquet_path, aggregate_path):
                    aggregate_paths.append((table_name, aggregate_path))

        if "bureau_balance" in converted and "bureau" in converted:
            balance_features_path = interim_dir / "bureau_balance_features.parquet"
            if _aggregate_bureau_balance(
                connection,
                interim_dir / "bureau_balance.parquet",
                interim_dir / "bureau.parquet",
                interim_dir,
                balance_features_path,
            ):
                aggregate_paths.append(("bureau_balance", balance_features_path))

        for table_name in ("application_train", "application_test"):
            if table_name not in converted:
                stale_output = processed_dir / f"{table_name}_features.parquet"
                stale_output.unlink(missing_ok=True)
                continue
            output_path = processed_dir / f"{table_name}_features.parquet"
            _join_features(connection, table_name, interim_dir, output_path, aggregate_paths)
    finally:
        connection.close()

    outputs = {
        name: str(processed_dir / f"{name}_features.parquet")
        for name in ("application_train", "application_test")
        if (processed_dir / f"{name}_features.parquet").is_file()
    }
    return {
        "converted_tables": converted,
        "aggregated_tables": [name for name, _ in aggregate_paths],
        "outputs": outputs,
        "threads": threads,
    }


def data_status() -> dict[str, Any]:
    """Return local data readiness without reading dataset contents into memory."""
    settings = get_settings()
    demo_path = settings.data_dir / "processed" / "demo_train.parquet"
    kaggle_train = settings.data_dir / "processed" / "application_train_features.parquet"
    kaggle_test = settings.data_dir / "processed" / "application_test_features.parquet"
    return {
        "mode": settings.data_mode,
        "max_threads": settings.max_threads,
        "data_dir": str(settings.data_dir),
        "kaggle_dir": str(settings.kaggle_dir),
        "kaggle_application_train_found": (
            settings.kaggle_dir / "application_train.csv"
        ).is_file(),
        "synthetic_dataset_ready": demo_path.is_file(),
        "kaggle_train_features_ready": kaggle_train.is_file(),
        "kaggle_test_features_ready": kaggle_test.is_file(),
    }
