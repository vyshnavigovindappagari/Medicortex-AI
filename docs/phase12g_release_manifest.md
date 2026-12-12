# MediCortex AI — Phase 12G Release Candidate Manifest

**Generated:** `2026-12-12`
**Workspace:** `C:\Projects\Medicortex-AI`
**Git Branch / Commit:** `master` (unborn initial repository — no commits yet)
**Dataset Status:** Synthetic testing fixtures (`is_synthetic=True`); genuine MIMIC-IV / MIMIC-IV-Note access pending PhysioNet credentialing & DUA.

---

## 1. Verified Toolchain & Runtime Environment

| Component | Verified Version |
| :--- | :--- |
| Python (`.venv312`) | `Python 3.12.10` |
| Node.js / npm | `v24.20.0` / `11.19.0` |
| PostgreSQL (Local 18) | `postgres (PostgreSQL) 18.7` |
| Alembic Head Revision | `ff11cfafec10 (head)` |
| Docker / Compose CLI | `Docker version 29.10.1` / `Docker Compose version v5.8.1` |
| Core Python ML Stack | `fastapi==0.166.0`, `sqlalchemy==2.1.10`, `psycopg==3.3.10`, `alembic==1.20.1`, `torch==2.15.0+cpu`, `torch-geometric==2.8.1`, `transformers==5.27.0`, `lightgbm==4.7.0`, `shap==0.54.1`, `captum==0.9.0`, `setuptools==84.2.1` |

---

## 2. Dependency & Packaging Manifests

- Root Python config: [pyproject.toml](file:///c:/Projects/Medicortex-AI/pyproject.toml)
- Backend API requirements: [backend/requirements.txt](file:///c:/Projects/Medicortex-AI/backend/requirements.txt)
- ML Phase 5A–8 requirements:
  - [ml/requirements-core.txt](file:///c:/Projects/Medicortex-AI/ml/requirements-core.txt)
  - [ml/requirements-branch-a.txt](file:///c:/Projects/Medicortex-AI/ml/requirements-branch-a.txt)
  - [ml/requirements-branch-b.txt](file:///c:/Projects/Medicortex-AI/ml/requirements-branch-b.txt)
  - [ml/requirements-phase8.txt](file:///c:/Projects/Medicortex-AI/ml/requirements-phase8.txt)
  - [ml/requirements-ml.txt](file:///c:/Projects/Medicortex-AI/ml/requirements-ml.txt)
- Frontend manifest & lockfile: [frontend/package.json](file:///c:/Projects/Medicortex-AI/frontend/package.json), [frontend/package-lock.json](file:///c:/Projects/Medicortex-AI/frontend/package-lock.json)

---

## 3. Protected Baseline & Audit Artifacts (`141` Protected Files Verified)

- **Baseline Inventory (`141` files + `.env`):** [ml_artifacts/audits/phase_12b_part3/baseline_inventory.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12b_part3/baseline_inventory.json) — `0` mismatches, `.env` SHA-256 intact (`46ae17566b99fdd8f6dcc638584b1cdd44c255f413546ab45054de3a957869cf`).
- **Schema Hash (`93` structured features, `mortality` & `readmission_30d`):** `99c5792d113b31d5a69ad81edcecf0af42bfe03c96c1f6be4b6ca0761ef69320`
- **Phase 5C–8 Protected Artifact Roots (Unmodified):**
  - `data/raw/synthetic/`, `data/reference/`, `data/processed/`
  - `ml_artifacts/preprocessing/` (`feature_store_manifest.json`)
  - `ml_artifacts/branch_a/` (`mortality` & `readmission_30d` LightGBM, genuine `Bio_ClinicalBERT`, Late-Fusion MLP, Platt calibration)
  - `ml_artifacts/branch_b/` (`graphsage_bpr.pt` & vocabularies)
  - `ml_artifacts/explainability/` (`shap`, `integrated_gradients`, `gnn_explainer`, `patient_reports`)
- **Phase 12B–12G Verification & Audit Records:**
  - [ml_artifacts/audits/phase_12b_part3/phase_12b_part3_verification.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12b_part3/phase_12b_part3_verification.json)
  - [ml_artifacts/audits/phase_12d/phase12d_validation_report.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12d/phase12d_validation_report.json)
  - [ml_artifacts/audits/phase_12e/phase12e_verification_report.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12e/phase12e_verification_report.json)
  - [ml_artifacts/audits/phase_12f/phase12f_release_verification.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12f/phase12f_release_verification.json)
  - [ml_artifacts/audits/phase_12g/pip_audit_report.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12g/pip_audit_report.json)
  - [ml_artifacts/audits/phase_12g/pip_audit_post_remediation.json](file:///c:/Projects/Medicortex-AI/ml_artifacts/audits/phase_12g/pip_audit_post_remediation.json)

---

## 4. Container & Deployment Assets

- [docker-compose.yml](file:///c:/Projects/Medicortex-AI/docker-compose.yml) (validated via `docker compose config --quiet` exit `0`)
- [backend/Dockerfile](file:///c:/Projects/Medicortex-AI/backend/Dockerfile) (backend container build network-blocked in current environment)
- [frontend/Dockerfile](file:///c:/Projects/Medicortex-AI/frontend/Dockerfile) & [frontend/nginx.conf](file:///c:/Projects/Medicortex-AI/frontend/nginx.conf) (`medicortex-ai-frontend:latest`, `74.8MB`, built and verified live)
- [docker/postgres/init-schemas.sql](file:///c:/Projects/Medicortex-AI/docker/postgres/init-schemas.sql)
- [scripts/db_backup_restore.py](file:///c:/Projects/Medicortex-AI/scripts/db_backup_restore.py)
