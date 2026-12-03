"""Initial API shell; business endpoints are added with the product stages."""

from fastapi import FastAPI

from aurel import __version__
from aurel.config import get_settings

app = FastAPI(title="AUREL Credit Risk Platform", version=__version__)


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
