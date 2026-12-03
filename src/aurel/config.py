"""Environment-backed application settings and resource-safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _project_root() -> Path:
    configured = os.getenv("AUREL_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "pyproject.toml").is_file():
        return source_root
    return Path.cwd().resolve()


PROJECT_ROOT = _project_root()


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True)
class Settings:
    """Resolved paths and bounded runtime options for one AUREL process."""

    data_mode: str
    data_dir: Path
    artifact_dir: Path
    max_threads: int
    random_seed: int
    kaggle_dir: Path


def get_settings() -> Settings:
    """Read settings from the environment, rejecting unsafe/invalid values."""
    data_mode = os.getenv("AUREL_DATA_MODE", "synthetic").strip().lower()
    if data_mode not in {"synthetic", "kaggle"}:
        raise ValueError("AUREL_DATA_MODE must be 'synthetic' or 'kaggle'")

    data_dir = Path(os.getenv("AUREL_DATA_DIR", PROJECT_ROOT / "data")).expanduser()
    artifact_dir = Path(os.getenv("AUREL_ARTIFACT_DIR", PROJECT_ROOT / "artifacts")).expanduser()
    kaggle_dir = Path(os.getenv("AUREL_KAGGLE_DIR", data_dir / "raw")).expanduser()
    return Settings(
        data_mode=data_mode,
        data_dir=data_dir.resolve(),
        artifact_dir=artifact_dir.resolve(),
        max_threads=_bounded_int("AUREL_MAX_THREADS", 4, 1, 4),
        random_seed=_bounded_int("AUREL_RANDOM_SEED", 42, 0, 2**31 - 1),
        kaggle_dir=kaggle_dir.resolve(),
    )
