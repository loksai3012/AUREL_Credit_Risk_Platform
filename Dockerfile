FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AUREL_HOME=/app \
    AUREL_DATA_DIR=/app/data \
    AUREL_KAGGLE_DIR=/app/data/raw \
    AUREL_ARTIFACT_DIR=/app/artifacts \
    AUREL_DATA_MODE=synthetic \
    AUREL_MAX_THREADS=4

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY web ./web

RUN python -m pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 aurel \
    && mkdir -p /app/data/raw /app/data/interim /app/data/processed /app/artifacts \
    && chown -R aurel:aurel /app/data /app/artifacts

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["aurel", "serve", "--host", "0.0.0.0", "--port", "8000"]
