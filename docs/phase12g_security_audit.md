# MediCortex AI — Phase 12G Security & Dependency Audit Report

**Audit Scope:** Synthetic-data release candidate (`c:\Projects\Medicortex-AI`), Python `3.12.10` (`.venv312`), Node `v24.20.0`, FastAPI backend, Nginx/React frontend, PostgreSQL `18.7`, and container definitions.
**Provenance Notice:** Research software trained solely on synthetic data (`is_synthetic=True`). Not clinically validated; not cleared for public deployment.

---

## 1. Python & Node Dependency Vulnerability Audit

### Python (`pip-audit 2.10.1` + OSV Query + `pip check`)
- **Initial `pip-audit` Scan (`ml_artifacts/audits/phase_12g/pip_audit_report.json`):**
  - Detected **3 distinct advisories (5 findings)** in build/packaging dependency **`setuptools 78.1.0`** (`Required-by: torch`; zero `pkg_resources` usage across `backend/`, `ml/`, `torch`, `torch_geometric`, `shap`, or `captum`):
    1. `PYSEC-2025-49` / `CVE-2025-47273` (`PackageIndex._download_url` path traversal; fixed in `78.1.1`)
    2. `PYSEC-2026-3447` / `CVE-2026-59890` (`FileList` `MANIFEST.in` Unicode normalization exclusion bypass; fixed in `83.0.0`)
    3. `GHSA-xmj3-9gf7-h52w` (`wheel.py` Windows `namespace_packages.txt` traversal; fixed in `84.1.0`)
  - **Runtime PyPI Skip (`torch 2.15.0+cpu`):** Local `+cpu` index build not indexed on PyPI; audited separately via OSV (`https://api.osv.dev/v1/query` for PyPI `torch` `2.15.0`) -> `{}` (**0 advisories**).
- **Safe Remediation:**
  - Verified metadata compatibility (`torch` requires `setuptools>=77.0.3` with no upper cap) and zero runtime `pkg_resources` imports.
  - Upgraded `setuptools` from `78.1.0` -> **`84.2.1`** cleanly in `.venv312` and added `"setuptools>=84.1.0"` to [backend/Dockerfile](file:///c:/Projects/Medicortex-AI/backend/Dockerfile).
- **Post-Remediation Verification (`ml_artifacts/audits/phase_12g/pip_audit_post_remediation.json`):**
  - `pip check`: **`No broken requirements found.`**
  - `pip-audit`: **`No known vulnerabilities found`** (0 CVEs across all PyPI-indexed packages; `torch 2.15.0+cpu` verified clean via OSV `{}`).

### Frontend (`npm audit --audit-level=moderate`)
- Verified `npm --prefix frontend audit --audit-level=moderate`: **`found 0 vulnerabilities`**.

---

## 2. Application, API & Data Security Controls

| Control Domain | Implementation Evidence | Verification Status |
| :--- | :--- | :--- |
| **JWT Authentication & Expiration** | `backend/app/core/security.py` (`PyJWT` HS256, `exp`/`iat`/`type=access` claims); rejects empty/`CHANGE_ME` secret with `503`. | **PASS** (`test_security_rbac.py`, live proxy `401` checks) |
| **Password Hashing** | `passlib 1.9.6` + `bcrypt 5.1.0` (`CryptContext(schemes=["bcrypt"])`); `User.__repr__` & Pydantic schemas exclude `hashed_password`. | **PASS** (`test_security_rbac.py`, `test_phase4_apis.py`) |
| **RBAC Enforcement** | `backend/app/api/deps.py` (`require_admin`, `require_clinical_writer`, `require_authenticated`), public `/register` assigns `researcher` only, `/users` & `/safety` writes require `admin`, EHR clinical CRUD writes require `clinician`/`admin`, inactive accounts blocked (`403`). | **PASS** (`test_phase4_apis.py`, `test_phase11_e2e_security.py`, `test_phase12d_api_failure_recovery.py`) |
| **Rate Limiting & Input Validation** | `backend/app/core/rate_limit.py` sliding-window `429` limiter on risk/CDSS/XAI endpoints; Pydantic v2 `extra="forbid"` schemas reject malformed payloads & SQLi/type anomalies (`422`). | **PASS** (`test_phase9_model_registry_and_schemas.py`, `test_phase11_e2e_security.py`, `test_phase12d_api_failure_recovery.py`) |
| **Temporal & Clinical Safety Guards** | Pre-index `< prediction_index_time` validation (`422`), billing diagnosis & mortality discharge summary blocks (`422`), deterministic `SafetyScreener` cannot be overridden by ML/XAI. | **PASS** (`test_phase9_cdss_apis.py`, `test_phase12d_api_failure_recovery.py`, `test_phase12d_synthetic_validation.py`) |
| **Secret & PHI Log Redaction** | `backend/app/core/logging_config.py` (`SensitiveDataRedactionFilter`) installed across root, `uvicorn`, `uvicorn.access`, `uvicorn.error`, `fastapi` loggers; scrubs `JWT_SECRET_KEY`, `POSTGRES_PASSWORD`, `DATABASE_URL`, `Bearer` tokens, and `clinical_note_text`. | **PASS** (`test_phase12e_logging_security.py`, live server log audit) |
| **Error Sanitization** | `backend/app/main.py` returns generic JSON on unhandled `Exception` (`500`), `SQLAlchemyError` (`503`), and `JwtConfigurationError` (`503`) without tracebacks or secrets. | **PASS** (`test_phase12d_api_failure_recovery.py`) |
| **Database Privilege & Credential Safety** | URL built safely via SQLAlchemy `URL.create()` (`backend/app/core/config.py`); live `medicortex_user` verified `rolcreatedb = false`; `.env` excluded by `.gitignore` & `.dockerignore`. | **PASS** (`test_db_constraints.py`, live PG baseline inspection) |

---

## 3. Container & Network Hardening

| Control | Implementation Evidence | Status / Notes |
| :--- | :--- | :--- |
| **Backend Non-Root User** | `backend/Dockerfile` creates and switches to `USER appuser`. | **PASS** |
| **No-New-Privileges** | `docker-compose.yml` configures `security_opt: ["no-new-privileges:true"]` and `init: true` for `postgres`, `backend`, and `frontend`. | **PASS** (verified live on `mc_p12e_fe` / `mc_p12f_fe`) |
| **Read-Only Volume Mounts** | `docker-compose.yml` mounts `./ml_artifacts`, `./data/reference`, `./data/processed`, `./data/processed_versions` strictly `:ro`; PostgreSQL has no host port published by default. | **PASS** |
| **Nginx Headers & Upload Limit** | `frontend/nginx.conf` sets `client_max_body_size 10m;`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`. | **PASS** (verified HTTP response headers live) |
| **Frontend Container User** | Official `nginx:1.27-alpine` listens on unprivileged host-mapped port `80` inside container (`USER nginx` non-root port `>1024` switch not applied to preserve port-80 Compose contract). | **OBSERVATION** (mitigated by `no-new-privileges:true` & read-only static assets) |
| **TLS Termination** | Local/isolated HTTP deployment only; public HTTPS/TLS reverse proxy required before any external staging or production exposure. | **PENDING FOR PUBLIC DEPLOY** |
