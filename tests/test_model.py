import json

import pandas as pd
import pytest

from aurel.data import generate_synthetic_data
from aurel.model import load_model_bundle, score_applicants, train_model


def test_training_persists_holdout_metrics_and_scores_an_applicant(tmp_path):
    training_path = tmp_path / "demo_train.parquet"
    artifact_dir = tmp_path / "artifacts"
    generate_synthetic_data(training_path, rows=1200, seed=42, threads=2)

    result = train_model(training_path, artifact_dir)
    model, metadata = load_model_bundle(artifact_dir)
    scores = score_applicants(
        [
            {
                "AGE_YEARS": 35,
                "AMT_INCOME_TOTAL": 55000,
                "AMT_CREDIT": 25000,
                "EXT_SOURCE_SCORE": 0.7,
            }
        ],
        artifact_dir,
    )
    saved_metadata = json.loads((artifact_dir / "model_metadata.json").read_text())

    assert model is not None
    assert result["rows_total"] == 1200
    assert result["rows_train"] + result["rows_test"] == 1200
    assert 0 <= result["metrics"]["roc_auc"] <= 1
    assert 0 <= result["metrics"]["average_precision"] <= 1
    assert result["max_threads"] <= 4
    assert saved_metadata["metrics"] == result["metrics"]
    assert metadata["decision_threshold"] == 0.5
    assert 0 <= scores[0]["default_probability"] <= 1
    assert scores[0]["risk_band"] in {"low", "medium", "high"}
    with pytest.raises(ValueError, match="unsupported fields"):
        score_applicants([{"UNKNOWN_FEATURE": 1}], artifact_dir)


def test_training_requires_both_target_classes(tmp_path):
    training_path = tmp_path / "single_class.parquet"
    generate_synthetic_data(training_path, rows=300, seed=1, threads=1)
    single_class_path = tmp_path / "all_zero.parquet"
    frame = pd.read_parquet(training_path)
    frame["TARGET"] = 0
    frame.to_parquet(single_class_path, index=False)

    with pytest.raises(ValueError, match="at least 10 examples"):
        train_model(single_class_path, tmp_path / "unused-artifacts")
