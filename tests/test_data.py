import duckdb
import pandas as pd
import pytest

from aurel.data import data_status, generate_synthetic_data, prepare_kaggle_data


def test_synthetic_parquet_is_reproducible_and_has_no_row_leakage(tmp_path):
    first_path = tmp_path / "first.parquet"
    second_path = tmp_path / "second.parquet"

    first = generate_synthetic_data(first_path, rows=800, seed=7, threads=2)
    second = generate_synthetic_data(second_path, rows=800, seed=7, threads=2)
    connection = duckdb.connect()
    try:
        rows = connection.execute(
            "SELECT * FROM read_parquet(?) ORDER BY SK_ID_CURR", [str(first_path)]
        ).fetchdf()
        second_rows = connection.execute(
            "SELECT * FROM read_parquet(?) ORDER BY SK_ID_CURR", [str(second_path)]
        ).fetchdf()
    finally:
        connection.close()

    pd.testing.assert_frame_equal(rows, second_rows)
    assert first["rows"] == second["rows"] == 800
    assert 0 < first["default_rate"] < 1
    assert "TARGET" in rows.columns
    assert rows["SK_ID_CURR"].is_unique


def test_kaggle_prepare_aggregates_auxiliary_csvs_out_of_core(tmp_path):
    kaggle_dir = tmp_path / "kaggle"
    data_dir = tmp_path / "workspace-data"
    kaggle_dir.mkdir()
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "AMT_INCOME_TOTAL": [40000, 30000, 70000],
        }
    ).to_csv(kaggle_dir / "application_train.csv", index=False)
    pd.DataFrame(
        {"SK_ID_CURR": [1, 1, 2], "AMT_CREDIT_SUM": [100, 300, 500], "DAYS_CREDIT": [-3, -9, -1]}
    ).to_csv(kaggle_dir / "bureau.csv", index=False)
    pd.DataFrame(
        {"SK_ID_CURR": [1, 2], "SK_ID_PREV": [11, 12], "TARGET": [0, 0]}
    ).to_csv(kaggle_dir / "application_test.csv", index=False)

    result = prepare_kaggle_data(kaggle_dir, data_dir, threads=2)
    connection = duckdb.connect()
    try:
        rows = connection.execute(
            "SELECT SK_ID_CURR, bureau_row_count, bureau_amt_credit_sum_mean "
            "FROM read_parquet(?) ORDER BY SK_ID_CURR",
            [result["outputs"]["application_train"]],
        ).fetchall()
    finally:
        connection.close()

    assert result["converted_tables"] == [
        "application_train",
        "application_test",
        "bureau",
    ]
    assert result["aggregated_tables"] == ["bureau"]
    assert rows == [(1, 2, 200.0), (2, 1, 500.0), (3, None, None)]
    assert data_status()["mode"] == "synthetic"


def test_kaggle_prepare_requires_application_train(tmp_path):
    with pytest.raises(FileNotFoundError, match="application_train.csv"):
        prepare_kaggle_data(tmp_path / "missing", tmp_path / "data")


def test_kaggle_prepare_does_not_reuse_an_old_aggregate(tmp_path):
    kaggle_dir = tmp_path / "kaggle"
    data_dir = tmp_path / "workspace-data"
    kaggle_dir.mkdir()
    pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1]}).to_csv(
        kaggle_dir / "application_train.csv", index=False
    )
    bureau_path = kaggle_dir / "bureau.csv"
    pd.DataFrame({"SK_ID_CURR": [1], "AMT_CREDIT_SUM": [100]}).to_csv(
        bureau_path, index=False
    )
    prepare_kaggle_data(kaggle_dir, data_dir, threads=1)

    pd.DataFrame({"UNEXPECTED_KEY": [1], "AMT_CREDIT_SUM": [100]}).to_csv(
        bureau_path, index=False
    )
    result = prepare_kaggle_data(kaggle_dir, data_dir, threads=1)
    connection = duckdb.connect()
    try:
        columns = {
            row[0]
            for row in connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)",
                [result["outputs"]["application_train"]],
            ).fetchall()
        }
    finally:
        connection.close()

    assert result["aggregated_tables"] == []
    assert "bureau_row_count" not in columns


def test_kaggle_prepare_aggregates_bureau_balance_through_bureau_map(tmp_path):
    kaggle_dir = tmp_path / "kaggle"
    data_dir = tmp_path / "workspace-data"
    kaggle_dir.mkdir()
    pd.DataFrame({"SK_ID_CURR": [1, 2], "TARGET": [0, 1]}).to_csv(
        kaggle_dir / "application_train.csv", index=False
    )
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "SK_ID_BUREAU": [10, 11, 12],
            "AMT_CREDIT_SUM": [100, 200, 300],
        }
    ).to_csv(kaggle_dir / "bureau.csv", index=False)
    pd.DataFrame(
        {
            "SK_ID_BUREAU": [10, 10, 11, 12],
            "MONTHS_BALANCE": [-1, -2, -1, -1],
            "STATUS": ["0", "1", "C", "2"],
        }
    ).to_csv(kaggle_dir / "bureau_balance.csv", index=False)

    result = prepare_kaggle_data(kaggle_dir, data_dir, threads=2)
    connection = duckdb.connect()
    try:
        rows = connection.execute(
            "SELECT SK_ID_CURR, bureau_balance_row_count, "
            "bureau_balance_months_balance_mean, bureau_balance_status_mean "
            "FROM read_parquet(?) ORDER BY SK_ID_CURR",
            [result["outputs"]["application_train"]],
        ).fetchall()
    finally:
        connection.close()

    assert result["aggregated_tables"] == ["bureau", "bureau_balance"]
    assert rows == [(1, 3, -4 / 3, 0.5), (2, 1, -1.0, 2.0)]


def test_synthetic_data_rejects_too_few_rows(tmp_path):
    with pytest.raises(ValueError, match="at least 200"):
        generate_synthetic_data(tmp_path / "small.parquet", rows=199)
