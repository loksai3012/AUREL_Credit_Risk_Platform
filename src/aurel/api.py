"""HTTP API and dashboard routes for the local AUREL application."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aurel import __version__
from aurel.config import PROJECT_ROOT, get_settings
from aurel.data import data_status
from aurel.model import score_applicants, train_model

app = FastAPI(title="AUREL Credit Risk Platform", version=__version__)
app.mount("/static", StaticFiles(directory=PROJECT_ROOT / "web"), name="static")


class ScoreRequest(BaseModel):
    """Applicant feature records accepted by the local scoring endpoint."""

    applicants: list[dict[str, Any]] = Field(min_length=1, max_length=100)


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    """Serve the local dashboard without a separate frontend build service."""
    return FileResponse(PROJECT_ROOT / "web" / "index.html")


@app.get("/api/health")
def health() -> dict[str, str | int]:
    """Report process readiness and the configured demo/data mode."""
    settings = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "data_mode": settings.data_mode,
        "max_threads": settings.max_threads,
    }


@app.get("/api/status")
def status() -> dict[str, Any]:
    """Report dataset and model readiness for the dashboard."""
    current = data_status()
    settings = get_settings()
    current["model_ready"] = (
        (settings.artifact_dir / "model.joblib").is_file()
        and (settings.artifact_dir / "model_metadata.json").is_file()
    )
    current["dataset_ready"] = (
        current["synthetic_dataset_ready"]
        if settings.data_mode == "synthetic"
        else current["kaggle_train_features_ready"]
    )
    return current


@app.get("/api/model/metrics")
def model_metrics() -> dict[str, Any]:
    """Return saved training metadata without loading model code into memory."""
    settings = get_settings()
    metadata_path = settings.artifact_dir / "model_metadata.json"
    model_path = settings.artifact_dir / "model.joblib"
    if not metadata_path.is_file() or not model_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="No trained model is available. Run `aurel train` or use the dashboard.",
        )
    with metadata_path.open(encoding="utf-8") as file:
        return json.load(file)


@app.post("/api/model/train")
def train() -> dict[str, Any]:
    """Train and evaluate the current configured dataset."""
    try:
        return train_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/score")
def score(request: ScoreRequest) -> dict[str, Any]:
    """Score one to 100 applicants against the persisted local model."""
    try:
        results = score_applicants(request.applicants)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"scores": results}
