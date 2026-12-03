import asyncio

import httpx

from aurel.api import app
from aurel.data import generate_synthetic_data


def request(method, path, **kwargs):
    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_dashboard_and_static_assets_are_served():
    page = request("GET", "/")
    script = request("GET", "/static/app.js")

    assert page.status_code == 200
    assert "AUREL | Credit Risk Lab" in page.text
    assert script.status_code == 200
    assert "refreshWorkspace" in script.text


def test_status_is_ready_for_synthetic_mode_and_reports_no_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AUREL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUREL_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("AUREL_DATA_MODE", "synthetic")

    response = request("GET", "/api/status")

    assert response.status_code == 200
    assert response.json()["mode"] == "synthetic"
    assert response.json()["max_threads"] <= 4
    assert response.json()["dataset_ready"] is False
    assert response.json()["model_ready"] is False


def test_score_and_metrics_explain_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AUREL_ARTIFACT_DIR", str(tmp_path / "artifacts"))

    metrics = request("GET", "/api/model/metrics")
    score = request(
        "POST",
        "/api/score",
        json={"applicants": [{"AGE_YEARS": 35}]},
    )

    assert metrics.status_code == 404
    assert "No trained model" in metrics.json()["detail"]
    assert score.status_code == 409
    assert "run `aurel train`" in score.json()["detail"]


def test_score_request_limits_batch_size():
    response = request(
        "POST",
        "/api/score",
        json={"applicants": [{}] * 101},
    )

    assert response.status_code == 422


def test_training_metrics_and_scoring_work_end_to_end(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    monkeypatch.setenv("AUREL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("AUREL_ARTIFACT_DIR", str(artifacts_dir))
    monkeypatch.setenv("AUREL_DATA_MODE", "synthetic")
    generate_synthetic_data(
        data_dir / "processed" / "demo_train.parquet",
        rows=1200,
        seed=42,
        threads=2,
    )

    trained = request("POST", "/api/model/train")
    metrics = request("GET", "/api/model/metrics")
    scored = request(
        "POST",
        "/api/score",
        json={
            "applicants": [
                {
                    "AGE_YEARS": 35,
                    "AMT_INCOME_TOTAL": 55000,
                    "AMT_CREDIT": 25000,
                    "EXT_SOURCE_SCORE": 0.7,
                }
            ]
        },
    )

    assert trained.status_code == 200
    assert metrics.status_code == 200
    assert metrics.json()["metrics"]["roc_auc"] == trained.json()["metrics"]["roc_auc"]
    assert scored.status_code == 200
    assert 0 <= scored.json()["scores"][0]["default_probability"] <= 1
