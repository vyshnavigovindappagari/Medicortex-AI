# MediCortex AI — Release Candidate Checklist & Reproducible Deployment Procedures

> **Release Scope:** Research-prototype synthetic-trained release candidate (`is_synthetic=True`). Not clinically validated, not trained on genuine MIMIC-IV data (PhysioNet access/DUA pending), and **not cleared for autonomous clinical use or public exposure**.

---

## 1. Pre-Deployment Configuration & Secret Gates

- [ ] Copy `.env.example` to local `.env` and populate non-placeholder `POSTGRES_USER`, `POSTGRES_PASSWORD`, and a 32+ byte random `JWT_SECRET_KEY` (zero `CHANGE_ME` substrings).
- [ ] Confirm `.env` is excluded by `.gitignore` and `.dockerignore` (never baked into Docker images).
- [ ] Confirm `DEBUG=false` and `APP_ENV=production` in containerized `.env` / Compose runtime.
- [ ] Restrict `CORS_ORIGINS` strictly to intended local/staging origins (`http://localhost:5173`).

---

## 2. Protected Baseline & Dependency Audit Verification

```powershell
# Verify protected Phase 5C-9 baseline checksums (expected: 0 mismatches, 141 checked, env_ok: True)
.\.venv312\Scripts\python.exe -c "import hashlib, json; from pathlib import Path; b=json.loads(Path('ml_artifacts/audits/phase_12b_part3/baseline_inventory.json').read_text()); files=b['files']; mism=[p for p,meta in files.items() if not Path(p).exists() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=meta['sha256']]; assert not mism, mism; print('OK:', len(files))"

# Python environment dependency consistency & CVE audit
.\.venv312\Scripts\python.exe -m pip check
.\.venv312\Scripts\python.exe -m pip_audit

# Frontend npm dependency vulnerability audit (requires network for audit API or cached lockfile audit)
npm --prefix frontend audit --audit-level=moderate
```

---

## 3. Reproducible Container Build & Validation

```powershell
# 1. Validate Docker Compose schema and fail-fast secret interpolation
docker compose config -q

# 2. Build frontend & backend images cleanly
docker compose build frontend
docker compose build backend

# 3. Start isolated stack cleanly with dedicated Compose project & host ports
$env:BACKEND_PORT="18000"
$env:FRONTEND_PORT="15173"
docker compose -p medicortex_rc up -d --wait

# 4. Verify live health, proxy, headers, and Alembic schema head
curl -fsS http://127.0.0.1:15173/api/v1/health
docker compose -p medicortex_rc exec -T backend alembic -c backend/alembic.ini current
```

---

## 4. Database Persistence, Backup & Restore Verification

```powershell
# 1. Take SHA-256 verified pg_dump (-Fc) archive
.\.venv312\Scripts\python.exe scripts\db_backup_restore.py backup --mode compose --project-name medicortex_rc --output-dir .\backups\postgres

# 2. Verify archive SHA-256 & restore into target isolated DB
.\.venv312\Scripts\python.exe scripts\db_backup_restore.py restore --mode compose --project-name medicortex_rc --backup-file .\backups\postgres\<archive>.dump

# 3. Verify database survives container restart
docker compose -p medicortex_rc restart postgres backend frontend
curl -fsS http://127.0.0.1:15173/api/v1/health

# 4. Clean up isolated verification stack & volumes when done
docker compose -p medicortex_rc down -v
```

---

## 5. Full Verification Gate (Pre-Release Regression)

```powershell
.\.venv312\Scripts\python.exe -m pytest -v
npm --prefix frontend test
npm --prefix frontend run lint
npm --prefix frontend run build
```

Automated CI equivalents run via `.github/workflows/ci.yml`, and reproducible Phase 13 latency/memory profiling runs via `.\.venv312\Scripts\python.exe -m ml.evaluation.phase13_benchmark` (`ml_artifacts/audits/phase_13/phase13_validation_report.json`).

---

## 6. Mandatory Gates Before Genuine Clinical / Real MIMIC-IV Release

1. Verified PhysioNet credentialing, CITI training, and signed MIMIC-IV DUA.
2. Local SHA-256 verification of genuine `data/raw/mimic_iv/` and optional `data/raw/mimic_iv_note/`.
3. Isolated retraining (`--source mimic_iv`, `csv_gz` storage into `data/processed_versions/`) without modifying synthetic baseline artifacts.
4. External clinical validation, calibration audit, IRB/institutional security sign-off, TLS termination, and clinician-in-the-loop governance approval.
