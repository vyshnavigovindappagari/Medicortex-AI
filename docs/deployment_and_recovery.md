# MediCortex AI — Deployment, Security & Recovery Guide

> **Research Software Notice:** MediCortex AI is a clinical decision-support research prototype trained on synthetic development fixtures (`is_synthetic=True`). It is **not clinically validated** and must not be exposed publicly or used for autonomous clinical care without formal institutional approval, external validation, and operational governance.

---

## 1. Architecture & Container Topology

`docker-compose.yml` orchestrates three isolated services on an internal bridge network:

1. **`postgres` (`postgres:18-alpine`)**
   - Internal-only PostgreSQL database (no host port published by default).
   - Initializes schemas (`ehr`, `safety`) cleanly on first start via [init-schemas.sql](file:///c:/Projects/Medicortex-AI/docker/postgres/init-schemas.sql).
   - Persists database state in named volume `postgres_data:/var/lib/postgresql/data`.
   - Health check: `pg_isready -U ${POSTGRES_USER:-medicortex_user} -d ${POSTGRES_DB:-medicortex_db}`.

2. **`backend` ([backend/Dockerfile](file:///c:/Projects/Medicortex-AI/backend/Dockerfile))**
   - Built on `python:3.12-slim` with CPU-only PyTorch, FastAPI, SQLAlchemy 2.x (`psycopg 3`), Alembic, LightGBM, Transformers, PyTorch Geometric, SHAP, and Captum.
   - Runs as non-root `appuser` with `security_opt: ["no-new-privileges:true"]`.
   - Applies pending Alembic migrations (`alembic -c backend/alembic.ini upgrade head`) at container startup before launching `uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`.
   - Mounts reference, processed data, and trained ML artifacts strictly read-only (`:ro`):
     - `./ml_artifacts:/app/ml_artifacts:ro`
     - `./data/reference:/app/data/reference:ro`
     - `./data/processed:/app/data/processed:ro`
     - `./data/processed_versions:/app/data/processed_versions:ro`
   - Health check: `curl -fsS http://127.0.0.1:8000/api/v1/health`.

3. **`frontend` ([frontend/Dockerfile](file:///c:/Projects/Medicortex-AI/frontend/Dockerfile) + [nginx.conf](file:///c:/Projects/Medicortex-AI/frontend/nginx.conf))**
   - Multi-stage Vite build served by `nginx:1.27-alpine` with `no-new-privileges:true`.
   - Proxies `/api/*` directly to `http://backend:8000/api/` inside the Compose network (avoiding CORS exposure for browser traffic) and sets security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`).
   - Waits for `backend` (`condition: service_healthy`).

---

## 2. Environment & Secret Requirements

Secrets must live strictly in the operator's local `.env` file (excluded by `.gitignore` and `.dockerignore`; never committed or baked into Docker images):

- `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` (Compose fails fast via `${POSTGRES_PASSWORD:?...}` if missing).
- `JWT_SECRET_KEY` (Compose fails fast via `${JWT_SECRET_KEY:?...}` if unset, and runtime `backend/app/core/security.py` rejects empty or `CHANGE_ME` placeholders with HTTP `503`).
- `APP_ENV=production`, `DEBUG=false`, `CORS_ORIGINS=http://localhost:5173`.
- Runtime log scrubbing (`SensitiveDataRedactionFilter` in [logging_config.py](file:///c:/Projects/Medicortex-AI/backend/app/core/logging_config.py)) redacts configured secrets, `Bearer` tokens, PostgreSQL connection URIs, and `clinical_note_text` values from backend/uvicorn logs.

---

## 3. Build, Validation & Isolated Startup

Always validate configuration and build without publishing untrusted host ports unnecessarily:

```powershell
# 1. Validate rendered Compose configuration
docker compose config -q

# 2. Build frontend & backend images
docker compose build

# 3. Start an isolated test/staging stack cleanly using a dedicated project name
$env:BACKEND_PORT="18000"
$env:FRONTEND_PORT="15173"
docker compose -p medicortex_staging up -d --wait

# 4. Verify health endpoint
curl -fsS http://127.0.0.1:18000/api/v1/health
```

---

## 4. PostgreSQL Backup & Recovery Procedure

Use [db_backup_restore.py](file:///c:/Projects/Medicortex-AI/scripts/db_backup_restore.py) for atomic custom-format (`pg_dump -Fc`) backups with SHA-256 verification:

### Backup
```powershell
.\.venv312\Scripts\python.exe scripts\db_backup_restore.py backup `
  --project-name medicortex-ai `
  --output-dir .\backups\postgres
```
Produces a `.dump` archive via `.tmp` + `os.replace` alongside a `.meta.json` containing the SHA-256 digest and timestamp.

### Restore & Verify
```powershell
.\.venv312\Scripts\python.exe scripts\db_backup_restore.py restore `
  --project-name medicortex-ai `
  --backup-file .\backups\postgres\<archive>.dump
```
`restore` checks the companion `.meta.json` SHA-256 checksum before executing `pg_restore --clean --if-exists --no-owner --no-privileges`. Re-verify schemas and Alembic revision afterward:
```powershell
docker compose -p medicortex-ai exec -T backend alembic -c backend/alembic.ini current
curl -fsS http://127.0.0.1:8000/api/v1/health
```

---

## 5. Feature-Store Staging Recovery

When running partitioned `12B.3.0` feature-store preprocessing, all outputs stage under `.staging_<run_id>` before atomic commit and `active_version.json` update:
- An exception automatically removes the failed `.staging_<run_id>` directory and preserves the previously committed `active_version.json` target.
- After an abrupt host/process termination, remove any orphaned `.staging_*` directories under `data/processed_versions/` and `ml_artifacts/preprocessing_versions/`, validate the active store via `python -m ml.data_pipeline.run_pipeline --source mimic_iv --validate-only`, and re-run preprocessing into a fresh version tag.

---

## 6. Continuous Integration & Runtime Artifacts (Phase 13)

- Automated CI definition lives at `.github/workflows/ci.yml` covering Python unit tests (`pytest tests/unit -v` with non-production CI-only `POSTGRES_*` test environment variables), frontend lint/Vitest/Vite production build, and Docker Compose schema validation (`cp .env.example .env` + `docker compose --env-file .env.example config -q`).
- Runtime prediction ledger writes to configurable `PREDICTION_HISTORY_PATH` (`./ml_artifacts/runtime/prediction_history.jsonl` by default; container deployments keep `./ml_artifacts:/app/ml_artifacts:ro` unless an isolated writable volume is mapped for runtime history).
