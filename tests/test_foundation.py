import asyncio

import httpx

from aurel.api import app
from aurel.config import get_settings


def test_defaults_are_demo_first_and_thread_bounded(monkeypatch):
    monkeypatch.delenv("AUREL_DATA_MODE", raising=False)
    monkeypatch.delenv("AUREL_MAX_THREADS", raising=False)

    settings = get_settings()

    assert settings.data_mode == "synthetic"
    assert settings.max_threads == 4


def test_invalid_thread_limit_is_rejected(monkeypatch):
    monkeypatch.setenv("AUREL_MAX_THREADS", "5")

    try:
        get_settings()
    except ValueError as exc:
        assert "between 1 and 4" in str(exc)
    else:
        raise AssertionError("thread limit above four was accepted")


def test_health_endpoint_reports_safe_runtime_defaults(monkeypatch):
    monkeypatch.delenv("AUREL_DATA_MODE", raising=False)
    monkeypatch.delenv("AUREL_MAX_THREADS", raising=False)

    async def get_health():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.get("/api/health")

    response = asyncio.run(get_health())

    assert response.status_code == 200
    assert response.json()["data_mode"] == "synthetic"
    assert response.json()["max_threads"] <= 4
