FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/backend:/app/ml

WORKDIR /app

# libgomp1 is required by LightGBM; curl is used for container health checks
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Pipeline-Depth=0 -o Acquire::https::Timeout=120 -o Acquire::Retries=5 update \
    && apt-get -o Acquire::ForceIPv4=true -o Acquire::http::Pipeline-Depth=0 -o Acquire::https::Timeout=120 -o Acquire::Retries=5 install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt backend/requirements.txt
COPY ml/requirements-core.txt ml/requirements-core.txt
COPY ml/requirements-branch-a.txt ml/requirements-branch-a.txt
COPY ml/requirements-branch-b.txt ml/requirements-branch-b.txt
COPY ml/requirements-phase8.txt ml/requirements-phase8.txt

RUN pip install --default-timeout=120 --retries=10 --upgrade pip "setuptools>=84.1.0" \
    && pip install --default-timeout=120 --retries=10 --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0" \
    && pip install --default-timeout=120 --retries=10 -r backend/requirements.txt \
    && pip install --default-timeout=120 --retries=10 -r ml/requirements-phase8.txt

COPY pyproject.toml ./pyproject.toml
COPY backend ./backend
COPY ml ./ml
COPY data/reference ./data/reference

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/ml_artifacts /app/data/processed \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["sh", "-c", "alembic -c backend/alembic.ini upgrade head && exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000"]
