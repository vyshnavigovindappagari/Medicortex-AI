# MediCortex AI — Complete End-to-End Project Architecture, Implementation & Technology Audit

**Project Title:** *"MediCortex AI: A Multimodal and Explainable Framework for Patient-Centric Clinical Risk Assessment and Medication Decision Support"*
**Project Root:** `C:\Projects\Medicortex-AI`
**Audit Nature:** Strictly read-only, evidence-based technical & academic audit (no source files, `.env`, database rows, datasets, or model checkpoints altered).
**Last Verified Baseline Commit Referenced in Repo:** `dc0f56a1` (`Updated frontend UI and functionality`, followed by local uncommitted clinician-focused frontend refinements in `frontend/src/` and Phase 14 docs `docs/local_demo_guide.md`, `docs/phase14_local_demo_completion_report.md`).
**Primary Dataset Access Status:** **Synthetic Development Data Only (`is_synthetic=True`)**. Authorized PhysioNet **MIMIC-IV** / **MIMIC-IV-Note** credentialing and DUAs are **PENDING**.

---

## PART 1 — COMPLETE PROJECT OVERVIEW

### 1.1 What is MediCortex AI?
MediCortex AI is a full-stack **multimodal Clinical Decision Support System (CDSS) research prototype** designed to evaluate patient-specific short-term clinical risks (in-hospital mortality and 30-day hospital readmission) while ranking medication candidates subject to strict, independent deterministic drug-safety screening and model-specific explainability.

### 1.2 What Problem Does It Solve?
Hospitalized and complex-care patients face two coupled clinical challenges:
1. **Fragmented Clinical Risk Signals:** Critical risk indicators are split across structured time-series measurements (vitals/labs) and unstructured clinical notes. Single-modality models miss complementary context, while naive ML pipelines frequently suffer from **temporal data leakage** (inadvertently feeding discharge summaries, billing codes, or post-landmark labs into early prediction models) and **patient-split leakage** (splitting admissions of the same patient across train and test sets).
2. **Unsafe AI Medication Recommendations:** Data-driven medication recommenders optimize statistical co-occurrence without enforcing hard pharmacological boundaries (drug–drug interactions, allergies, renal thresholds, dose/route bounds). Conversely, pure rule engines cannot prioritize candidate therapies for complex multimorbidity.

### 1.3 Why Is This Project Needed?
- **Bridges Predictive ML and Clinical Safety Governance:** Demonstrates how deep learning (`Bio_ClinicalBERT`), gradient boosting (`LightGBM`), and heterogeneous Graph Neural Networks (`GraphSAGE + BPR`) can operate under **strict temporal cutoffs** (`charttime < index_time`) while guaranteeing that **ML scores and XAI outputs can never override deterministic pharmacological safety rules**.
- **Research Reproducibility:** Addresses real-world clinical AI pitfalls—probability miscalibration, unverified clinical note leakage, missing-lab silent failures (`unresolved` state instead of assuming safe), and non-grounded LLM hallucinations (via offline citation-grounded retrieval).

### 1.4 Main Objectives
1. Enforce **zero patient overlap** (`subject_id`-grouped 70/15/15 splits) and **strict pre-index temporal isolation** (`admittime + 24h` for mortality; `dischtime` with competing-death exclusion for 30-day readmission).
2. Fuse multimodal clinical inputs (**Branch A**: LightGBM OOF + Bio_ClinicalBERT + Late-Fusion MLP + validation-only Platt/Isotonic calibration) without sharing labels or metrics across branches.
3. Deliver **inductive medication candidate ranking** for unseen patients (**Branch B**: Hetero GraphSAGE + Bayesian Personalized Ranking) gated through an independent **Deterministic SafetyScreener**.
4. Provide **separated, non-causal post-hoc XAI** (`TreeSHAP`, `Captum LayerIntegratedGradients`, soft-mask `HeteroGNNExplainer`) with verified prediction invariance (`max_diff = 0.0`) and raw note PHI redaction.
5. Expose all capabilities through a **role-protected FastAPI + PostgreSQL + React clinical workspace** with auditable provenance metadata and schema integrity checks.

### 1.5 Intended Users
- **Clinicians (`clinician`):** Primary clinical reviewers assessing patient risk profiles, reviewing `"Medication Candidates (For Clinician Review)"`, reading XAI drivers, and managing de-identified synthetic EHR records (`POST/PATCH/DELETE`). Final judgment always remains with the clinician.
- **Clinical AI Researchers (`researcher`):** Default role on public registration; can inspect patient cohorts (read-only), run risk/CDSS/XAI evaluations, inspect model metadata/calibration/limitations, and query the offline Knowledge Assistant without mutating EHR records or safety rules.
- **System Administrators (`admin`):** Manage user accounts and RBAC roles (`/api/v1/users`), curate safety ingredients/rules (`/api/v1/safety/*`), and hold full EHR access.

### 1.6 Major Functionalities
- **Authentication & RBAC:** bcrypt password hashing, HS256 JWT Bearer auth, backend-enforced 3-role RBAC (`admin`, `clinician`, `researcher`).
- **Clinical Input Validation (`POST /api/v1/clinical-inputs/validate`):** Pydantic `extra="forbid"`, billing-code & post-index timestamp leakage rejection, missing-lab warnings, age-89+ handling.
- **Branch A Risk Prediction (`/api/v1/risk/*`):** Mortality (`24h`), 30-day readmission (`discharge`), or both; calibrated probabilities, uncertainty notes, missing-note fallback handling.
- **Branch B Medication Review & Safety (`/api/v1/cdss/*`):** Top-K unseen-patient ranking (`GraphSAGE + BPR`) passed through deterministic DDI, contraindication, allergy, organ-function, dose, and route checks returning separated `eligible_candidates`, `flagged_candidates`, and `unresolved_candidates`.
- **Explainable AI (`/api/v1/xai/*`):** `TreeSHAP` tabular attributions, `Captum Integrated Gradients` token attributions (PHI redacted), `HeteroGNNExplainer` edge/node attributions (`overridden_by_xai: false`), plus unified separated XAI reports.
- **Unified CDSS (`/api/v1/decision-support/assess`):** Orchestrates risk, medication safety, and separated XAI in one clinician review report.
- **Governance & Audit Tools:** Offline citation-grounded RAG Assistant (`/api/v1/rag/*`), anonymized JSONL Assessment History (`/api/v1/predictions/history`), centralized Model Provenance (`/api/v1/models/metadata`), and PostgreSQL backup/restore (`scripts/db_backup_restore.py`).

### 1.7 How MediCortex AI Differs from a Conventional Hospital Management System (HMS)
| Dimension | Conventional HMS | MediCortex AI |
|---|---|---|
| **Core Purpose** | Billing, scheduling, ADT, order entry, archival | Multimodal risk stratification, candidate therapy ranking, and pharmacological safety screening |
| **Temporal Handling** | Stores transactions passively | Enforces retrospective `< index_time` cutoffs and rejects billing codes in early risk predictions |
| **Medication Logic** | Static order entry or basic allergy string lookup | Inductive patient-diagnosis-medication GNN ranking + rule-based multi-axis `SafetyScreener` (`eligible`/`flagged`/`unresolved`) |
| **Missing Data Behavior** | Leaves blank fields ignored | Tracks 11 explicit missingness indicators, surfaces missing-info warnings, and refuses to assume unresolved safety checks as safe |
| **Transparency** | Black-box reports or no ML | Per-modality XAI (`TreeSHAP`, `IG`, `GNNExplainer`), calibration metadata, SHA-256 schema verification, and confidence notices |

### 1.8 Research Contributions
1. **End-to-End Leakage-Controlled Multimodal Architecture:** Unifies patient-grouped 5-fold LightGBM OOF scoring, fine-tuned `Bio_ClinicalBERT` note representations, and Late-Fusion MLP with validation-only Platt calibration and schema SHA-256 locks.
2. **Decoupled Dual-Branch Clinical Design:** Strictly separates prognostic risk estimation (Branch A) from therapy ranking (Branch B), sharing only governed patient/admission context without label or metric cross-contamination.
3. **Inductive Graph Ranking Constrained by Deterministic Safety Rules:** Evaluates unseen patients without graph retraining while separating `"Medication Candidates (For Clinician Review)"` into `eligible`, `flagged`, and `unresolved` (never assuming missing labs mean safe).
4. **Invariance-Verified Separate XAI Suite:** Explicitly separates tabular, text, and graph explanations with automated prediction-invariance (`max_diff = 0.0`) and non-override verification (`overridden_by_xai = false`).

### 1.9 Current Limitations
1. **Synthetic Data Only:** All trained weights (`6.1.0` & `7.1.0`) and saved evaluation metrics were trained/tested on small synthetic cohorts (`n=66` mortality admissions, `n=50` readmission admissions; `drugbank_ddi_sample.csv` has 8 synthetic ingredients). **No clinical efficacy is claimed.**
2. **PhysioNet MIMIC-IV Access Pending:** Neither MIMIC-IV nor MIMIC-IV-Note is downloaded; real-world generalization, large-scale subgroup fairness, and calibration reliability remain unverified until authorized training.
3. **Small-Sample Calibration Behavior:** Because validation splits contain only `9` (mortality) and `7` (readmission) synthetic rows, Platt calibration is flagged `experimental_small_sample` and test F1/sensitivity at threshold `0.5` is `0.0` on small synthetic test sets.
4. **Backend Docker Image Build Blocked Locally by Network Bandwidth:** Verified via `phase12g_final_engineering_report.md` and `phase13_completion_report.md` due to slow external APT/Docker Hub throughput (`~15–25 KB/s`), preventing full 3-container `docker compose up` locally even though `frontend` Docker image built and `docker compose config -q` passed.
5. **Live Browser Screenshot Capture Pending (`Phase 14`):** Chrome DevTools remote debugging was unavailable on the local workstation (`DevToolsActivePort` missing), though `vitest` and the Vite dev proxy were verified.

### 1.10 End-to-End Application Workflow (Login to Decision-Support Output)
1. **Login (`LoginPage.jsx` -> `POST /api/v1/auth/login`):** Backend verifies username/email + bcrypt hash via `auth_service.authenticate_user`, issues signed HS256 JWT. Frontend stores token in `window.sessionStorage` (`medicortex_access_token`) and mounts `Layout.jsx`.
2. **System Telemetry (`DashboardPage.jsx`):** Fetches `GET /api/v1/health` (PostgreSQL `ehr`/`safety` check), `GET /api/v1/decision-support/models/status`, `GET /api/v1/patients`, `GET /api/v1/safety/*`, and `GET /api/v1/predictions/history`.
3. **Clinical Intake (`PatientAssessmentPage.jsx` -> `POST /api/v1/clinical-inputs/validate`):** Clinician enters or loads a preset (`vitals_and_labs`, `pre_index_diagnoses`, `historical_medications`, `clinical_note_text`, `known_allergy_classes`). `PatientClinicalInput` validates age `18–120`, `extra="forbid"`, and `< prediction_index_time`.
4. **Decision Support Execution (`UnifiedCdssPage.jsx` -> `POST /api/v1/decision-support/assess`):**
   - `ModelRegistry` singleton loads cached Branch A (`LightGBM`, `Bio_ClinicalBERT`, `LateFusionMLP`, `ProbabilityCalibrator`, `SimpleImputer`, `StandardScaler`, `TreeSHAP`) and Branch B (`HeteroGraphSAGEBPR`) checkpoints.
   - Branch A computes 93-dim structured `x_s`, LightGBM `p_GBM`, Bio_ClinicalBERT pooled `z_t` (`768`-dim) + `p_text`, fuses `z_f = [x_s; p_GBM; z_t]` (`862`-dim), and calibrates via Platt scaler.
   - Branch B constructs an unseen-patient inductive `HeteroData` subgraph, computes BPR scores `h_u^T h_i`, and passes top-K + candidates to deterministic `SafetyScreener` (`eligible` / `flagged` / `unresolved`).
   - Phase 8 XAI computes `TreeSHAP`, `IntegratedGradients` (wordpiece-merged, PHI-redacted), and `HeteroGNNExplainer` separately.
   - `prediction_history_service.append_prediction_history()` logs a strictly PHI-free summary row to `ml_artifacts/runtime/prediction_history.jsonl`.
5. **Clinician Review Display:** UI renders calibrated mortality & readmission cards/charts, `"Medication Candidates (For Clinician Review)"` split into Eligible/Flagged/Unresolved, missing-info warnings, and separate XAI visualizations.

---

## PART 2 — COMPLETE TECHNOLOGY STACK

*(Every technology listed below was directly verified in `pyproject.toml`, `backend/requirements.txt`, `ml/requirements*.txt`, `frontend/package.json`, `docker-compose.yml`, Dockerfiles, or `.github/workflows/ci.yml`.)*

| Technology / Library | What It Is & Why Selected | Where Used & Exact File Paths | Dependent Components & Communication |
|---|---|---|---|
| **Python (`3.12.10` in `.venv312`, `>=3.10` in `pyproject.toml`)** | Primary backend, pipeline, ML, XAI, and QA runtime; rich AI/data ecosystem | All of `backend/`, `ml/`, `tests/`, `scripts/` | Executed via `.venv312`, `uvicorn`, `alembic`, `pytest` |
| **JavaScript (ES Modules, `.jsx`) & TypeScript Config** | Interactive browser UI (`frontend/src/*.jsx` uses JS/JSX; `tsconfig*.json` present from template setup, `oxlintrc.json` enables TS/React plugins) | `frontend/src/**/*.jsx`, `frontend/vite.config.js`, `frontend/tsconfig*.json` | Bundled by Vite into Nginx/browser static assets |
| **React (`^19.3.1`) & React DOM** | Component UI architecture with Context state (`AuthContext`, `ClinicalSessionContext`) | `frontend/package.json`, `frontend/src/App.jsx`, `pages/`, `components/` | Communicates with FastAPI via Axios `apiClient` (`services.js`) |
| **React Router DOM (`^7.18.7`)** | Declarative client-side routing with role guards (`ProtectedRoute`) | `frontend/src/App.jsx`, `components/Layout.jsx`, `ProtectedRoute.jsx` | Guards 12 routes + `/admin/users` admin check |
| **Vite (`^8.4.0`)** | Fast ES module bundler & dev server with `/api` proxy to `127.0.0.1:8000` | `frontend/vite.config.js`, `frontend/package.json` | Proxies `/api/*` during local dev; builds `frontend/dist/` |
| **Tailwind CSS (`^4.3.5` + `@tailwindcss/vite`)** | Utility-first enterprise healthcare design tokens (`#172554`, `#f6f8fc`, `#4f46e5`) | `frontend/src/index.css`, `frontend/vite.config.js`, all JSX pages | Zero-runtime CSS bundled by Vite |
| **Axios (`^1.22.0`), Recharts (`^3.11.3`), Lucide React (`^1.89.0`)** | HTTP client with JWT/401 interceptors; SVG risk/XAI charts; UI icons | `frontend/src/api/client.js`, `RiskResultsView.jsx`, `XaiVisualizers.jsx`, `DashboardPage.jsx` | Axios attaches `Bearer` token; Recharts visualizes backend arrays |
| **FastAPI (`>=0.115.0`) + Uvicorn (`>=0.32.0`)** | Async/typed Python ASGI API framework with automatic OpenAPI `/docs` | `backend/app/main.py`, `backend/app/api/v1/*.py`, `backend/app/api/deps.py` | Serves REST JSON to Frontend/Nginx; delegates to `services/` |
| **Pydantic (`>=2.9.0`) + `pydantic-settings` (`>=2.6.0`)** | Typed `.env` loading and strict request validation (`extra="forbid"`, temporal validators) | `backend/app/core/config.py`, `backend/app/schemas/*.py` | Blocks mass-assignment & post-index leakage (`422`) |
| **PostgreSQL (`18.7` host / `postgres:18-alpine` Compose)** | ACID relational storage isolating `ehr`, `safety`, and `public` schemas | `docker/postgres/init-schemas.sql`, `backend/app/core/database.py`, `scripts/db_backup_restore.py` | Accessed via SQLAlchemy + psycopg3; inspected by `/api/v1/health` & `SafetyScreener` |
| **SQLAlchemy (`2.x >=2.0.35`) + psycopg (`3 >=3.2.0`)** | Modern Python-typed ORM mappings (`Mapped`, `mapped_column`), `URL.create()`, pool `pre_ping` | `backend/app/core/database.py`, `backend/app/models/{ehr,safety,user}.py`, `services/` | Connects FastAPI services & `SafetyScreener` to PG18 |
| **Alembic (`>=1.14.0`)** | Schema-aware migrations (`include_schemas=True`) tracking `ehr`, `safety`, `public.users` | `backend/alembic.ini`, `backend/alembic/env.py`, `backend/alembic/versions/*.py` | Syncs ORM definitions cleanly to PostgreSQL |
| **PyJWT (`>=2.9.0`) + Passlib[bcrypt] (`>=1.7.4`)** | Stateless HS256 Bearer tokens & salted bcrypt password hashes + 3-role RBAC | `backend/app/core/security.py`, `backend/app/api/deps.py`, `services/auth_service.py` | Enforces fail-closed `JWT_SECRET_KEY` and per-endpoint roles |
| **Docker & Docker Compose (`v5.8.1` / `Docker 29.10.1`)** | Reproducible container packaging & read-only artifact bind mounts | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` | Connects `frontend` (Nginx) -> `backend` (Uvicorn) -> `postgres` |
| **Nginx (`nginx:1.27-alpine`)** | Serves React SPA bundle + reverse-proxies `/api/` to `backend:8000` with security headers | `frontend/nginx.conf`, `frontend/Dockerfile` | Terminates browser HTTP on port 80 (`5173:80` mapped) |
| **PyTorch (`2.15.0+cpu` in runtime, `>=2.4.0`)** | Deep learning runtime for `Bio_ClinicalBERT`, `LateFusionMLP`, `GraphSAGE+BPR`, XAI gradients | `ml/branch_a_risk/{clinical_bert_model,late_fusion_mlp}.py`, `ml/branch_b_medication/graphsage_bpr.py`, `ml/explainability/` | Loaded once by `ModelRegistry`; runs CPU inference |
| **LightGBM (`4.7.0`, `>=4.5.0`)** | Gradient-boosted decision trees on 93 structured clinical features + 5-fold patient OOF | `ml/branch_a_risk/lightgbm_model.py`, `ml/explainability/shap_explainer.py` | Produces `p_GBM` input to Late Fusion & TreeSHAP |
| **Hugging Face `transformers` (`5.27.0`) + `tokenizers`** | Loads genuine `emilyalsentzer/Bio_ClinicalBERT` tokenizer & encoder weights | `ml/branch_a_risk/clinical_bert_model.py`, `ml/data_pipeline/text_preprocessor.py` | Tokenizes 512-token chunks; supplies pooled `z_t` (`768`-dim) |
| **PyTorch Geometric (`torch-geometric >=2.6.0`)** | `HeteroData` graph & `SAGEConv` layers for inductive Patient–Diagnosis–Medication graph | `ml/branch_b_medication/{graph_builder,graphsage_bpr}.py` | Computes patient/med embeddings `h_u`, `h_i` for BPR ranking |
| **SHAP (`>=0.46.0`) & Captum (`>=0.7.0`)** | `shap.TreeExplainer` for LightGBM; `captum.attr.LayerIntegratedGradients` for BERT | `ml/explainability/{shap_explainer,integrated_gradients}.py` | Wrapped by `clinical_ml_service.py` & `/api/v1/xai/*` |
| **scikit-learn (`1.10.0`), NumPy (`2.5.5`), Pandas (`3.1.2`), SciPy, PyYAML, Faker, joblib** | Imputation, scaling, Platt/Isotonic calibration, `TfidfVectorizer` + `TruncatedSVD` RAG store, synthetic data, serialization | `ml/data_pipeline/`, `ml/branch_a_risk/calibration.py`, `ml/rag_knowledge/vector_store.py` | Shared across preprocessing, calibration, and offline RAG |
| **Testing & QA (`pytest`, `httpx`, `vitest`, Testing Library, `jsdom`, `oxlint`, `pip-audit`)** | Backend/ML unit & integration suites; React JSDOM UI verification; static lint; CVE auditing | `tests/`, `frontend/src/__tests__/`, `.github/workflows/ci.yml`, `frontend/.oxlintrc.json` | Automated gating in local verification & GitHub Actions CI |

---

## PART 3 — COMPLETE BACKEND IMPLEMENTATION

### 3.1 FastAPI Application Architecture & Core Infrastructure
- **Entry Point (`backend/app/main.py`):**
  - `create_app()` builds the `FastAPI` instance (`docs_url="/docs"`, `redoc_url="/redoc"`, `openapi_url="/openapi.json"`), mounts `CORSMiddleware` using `settings.cors_origins_list`, attaches `GET /`, includes `api_router` under `settings.API_V1_PREFIX` (`/api/v1`), and manages startup logging + shutdown `engine.dispose()` via `lifespan`.
  - **Centralized Domain & System Exception Handlers (`main.py` lines 63–130):**
    - `NotFoundError` -> `404`; `ConflictError` -> `409`; `DomainValidationError` -> `422`; `AuthenticationError` -> `401` (`WWW-Authenticate: Bearer`); `InactiveAccountError` -> `403`; `JwtConfigurationError` -> `503`; `SQLAlchemyError` -> `503` (redacted DB message); unhandled `Exception` -> `500` (generic error, no stacktrace leak).
- **Configuration (`backend/app/core/config.py`):**
  - `Settings(BaseSettings)` loads `.env` (`PROJECT_ROOT / ".env"`, `extra="ignore"`), marks `POSTGRES_PASSWORD`, `DATABASE_URL`, and `JWT_SECRET_KEY` with `repr=False`.
  - `build_database_url()` builds a `psycopg` 3 `URL.create(...)` safely (handling special characters like `@` in passwords without raw string parsing breakage) and rejects `CHANGE_ME` placeholders. `get_jwt_secret()` raises `ValueError` if missing or containing `CHANGE_ME` (no fallback secret).
- **Database Engine & Lazy Init (`backend/app/core/database.py`):**
  - Thread-safe lazy singleton `get_engine()`, `get_session_local()`, `SessionLocal()`, `__getattr__("engine")`, and FastAPI generator dependency `get_db()`. Module import does **not** require live DB credentials (added in Phase 13 CI fixes).
  - `check_database_health()` executes `SELECT 1` and queries `information_schema.schemata` verifying presence of `ehr` and `safety`.
- **Security, RBAC & Rate Limiting (`backend/app/core/security.py`, `backend/app/api/deps.py`, `backend/app/core/rate_limit.py`):**
  - `hash_password` / `verify_password` via Passlib `bcrypt`. `create_access_token` / `decode_access_token` via PyJWT HS256 enforcing `exp`, `sub`, `role`, and `type == "access"`.
  - `deps.py`: `get_current_user` (Bearer JWT -> `db.get(User, user_id)`), `get_current_active_user` (`403` if `not is_active`), `require_roles(...)`, plus reusable dependencies `require_admin` (`ADMIN`), `require_clinical_writer` (`ADMIN`, `CLINICIAN`), `require_authenticated` (all active roles).
  - `SlidingWindowRateLimiter` (`rate_limit(scope, max_requests, window_seconds)`): thread-safe per-`(scope, client_host, hash(Authorization))` sliding window returning `429` with `Retry-After` header.
- **PHI/Secret-Redacting Logging (`backend/app/core/logging_config.py`):**
  - `SensitiveDataRedactionFilter` + `scrub_sensitive_text()` scrub active settings secrets, PostgreSQL URI passwords (`postgresql://...`), `Bearer` tokens, secret key-value pairs, and `clinical_note_text`/`raw_text`/`note_text` snippets across `root`, `uvicorn`, `uvicorn.error`, `uvicorn.access`, and `fastapi` loggers.

### 3.2 Complete API Router & Endpoint Map (`/api/v1/*`)
Aggregated in `backend/app/api/v1/router.py`:

| Module & Prefix | Endpoints & Methods | Auth / Rate Limit | Backing Service / Schema / DB Tables |
|---|---|---|---|
| `health.py` (`/health`) | `GET /` | Public | `check_database_health()` -> PostgreSQL `ehr` & `safety` schemas |
| `auth.py` (`/auth`) | `POST /register`, `POST /login`, `POST /token`, `GET /me` | `/register`, `/login`, `/token` public; `/me` active user | `auth_service.py` -> `public.users`; `RegisterRequest` never accepts role (always `researcher`) |
| `users.py` (`/users`) | `GET /`, `GET /{user_id}`, `POST /`, `PATCH /{user_id}` | `require_admin` | `user_service.py` -> `public.users` (`UserCreate`, `UserUpdate`) |
| `patients.py` (`/patients`) | `GET /`, `GET /{subject_id}`, `POST /`, `PATCH /{subject_id}`, `DELETE /{subject_id}` | Read: `require_authenticated`; Write: `require_clinical_writer` | `patient_service.py` -> `ehr.patients` |
| `admissions.py` (`/admissions`) | `GET /`, `GET /{hadm_id}`, `POST /`, `PATCH /{hadm_id}`, `DELETE /{hadm_id}` | Read: `require_authenticated`; Write: `require_clinical_writer` | `admission_service.py` -> `ehr.admissions` (enforces `age >= 18` & index integrity) |
| `clinical_measurements.py` (`/clinical-measurements`) | CRUD (`GET`, `POST`, `PATCH`, `DELETE`) | Read: `require_authenticated`; Write: `require_clinical_writer` | `clinical_record_service.py` -> `ehr.clinical_measurements` |
| `clinical_notes.py` (`/clinical-notes`) | CRUD (`GET`, `POST`, `PATCH`, `DELETE`) | Read: `require_authenticated`; Write: `require_clinical_writer` | `clinical_record_service.py` -> `ehr.clinical_notes` |
| `diagnoses.py` (`/diagnoses`) | CRUD (`GET`, `POST`, `PATCH`, `DELETE`) | Read: `require_authenticated`; Write: `require_clinical_writer` | `clinical_record_service.py` -> `ehr.diagnoses` |
| `medications.py` (`/medications`) | CRUD (`GET`, `POST`, `PATCH`, `DELETE`) | Read: `require_authenticated`; Write: `require_clinical_writer` | `clinical_record_service.py` -> `ehr.medications` |
| `safety.py` (`/safety`) | Ingredients CRUD, DDI rules List/Get/Post/Delete, Contraindications List/Get/Post/Delete | Read: `require_authenticated`; Write: `require_admin` | `safety_service.py` -> `safety.drug_ingredients`, `ddi_rules`, `contraindication_rules` |
| `clinical_validation.py` (`/clinical-inputs`) | `POST /validate` | `require_authenticated`, `120/60s` | `clinical_ml_service.py`, `PatientClinicalInput` (`extra="forbid"`) |
| `risk_prediction.py` (`/risk`) | `POST /predict`, `POST /mortality`, `POST /readmission` | `require_authenticated`, `60/60s` | `clinical_ml_service` + `ModelRegistry` (Branch A) + `prediction_history_service` |
| `medication_cdss.py` (`/cdss`) | `POST /medications/recommend` (`60/60s`), `POST /safety/screen` (`120/60s`) | `require_authenticated` | `clinical_ml_service` + `ModelRegistry` (Branch B) + `SafetyScreener` (ORM/CSV) |
| `explainability.py` (`/xai`) | `POST /shap` (`60/60s`), `POST /integrated-gradients` (`20/60s`), `POST /gnn-explainer` (`30/60s`), `POST /unified` (`15/60s`) | `require_authenticated` | `clinical_ml_service` + Phase 8 explainers + `SafetyScreener` |
| `decision_support.py` (`/decision-support`) | `GET /models/status`, `POST /assess` (`15/60s`) | `require_authenticated` | Combines Branch A, Branch B + Safety, separated XAI, appends JSONL history |
| `predictions.py` (`/predictions`) | `GET /history`, `GET /history/{record_id}` | `require_authenticated` | `prediction_history_service.py` -> `ml_artifacts/runtime/prediction_history.jsonl` |
| `models_metadata.py` (`/models`) | `GET /metadata` | `require_authenticated` | `ModelRegistry.get_models_metadata_summary()` |
| `rag.py` (`/rag`) | `GET /sources` (`60/60s`), `POST /query` (`40/60s`) | `require_authenticated` | `ml/rag_knowledge/retriever.py` (`GroundedRagRetriever`) |

### 3.3 Backup & Restore (`scripts/db_backup_restore.py`)
- Implements `create_backup()`, `restore_backup()`, `verify_backup()`, `sha256_file()`. Supports `--mode compose` (`docker compose exec -T postgres pg_dump -Fc`) and `--mode local` (`pg_dump`/`pg_restore`/`psql` via `PGPASSWORD` env var without printing secrets), writes atomically via `.tmp` files, emits companion `.sha256` + JSON metadata manifests, and detects tampering before restore.

---

## PART 4 — COMPLETE DATABASE ARCHITECTURE

### 4.1 Schema Topology Verification
PostgreSQL runs version `18.7` (`medicortex_db`, owned/used by `medicortex_user`) initialized via `docker/postgres/init-schemas.sql` and managed by Alembic (`backend/alembic/env.py`, `include_schemas=True`):
1. **`ehr` Schema (EXISTS — 6 tables):** Stores structured longitudinal clinical encounters, pre-index vital/lab series, clinical notes, diagnoses, and prescriptions (`PATIENTS`, `ADMISSIONS`, `CLINICAL_MEASUREMENTS`, `CLINICAL_NOTES`, `DIAGNOSES`, `MEDICATIONS`). Separated cleanly from pharmacological reference data.
2. **`safety` Schema (EXISTS — 3 tables):** Stores canonical drug ingredients (`drug_ingredients`), interaction rules (`ddi_rules`), and deterministic contraindications (`contraindication_rules` with PostgreSQL `JSONB` `condition_spec`). Read by `SafetyScreener.from_db_session(db)` and curated only by Admins.
3. **`public` Schema (EXISTS — `users` + `alembic_version`):** Stores authentication/RBAC accounts (`public.users` from migration `ff11cfafec10`) and Alembic state.
4. **`audit` Schema (DOES NOT EXIST in PostgreSQL):** Explicitly verified across `backend/app/models/`, `backend/alembic/env.py`, and `docker/postgres/init-schemas.sql` — there is **no PostgreSQL `audit` schema**. Instead, MediCortex AI implements **isolated non-DB audit trails** via append-only JSONL/JSON files:
   - `ml_artifacts/runtime/prediction_history.jsonl` (anonymized API inference ledger managed by `prediction_history_service.py` — stores model/preprocessing versions, `feature_schema_hash`, calibrated probs, candidate counts, timestamps, user ID/role, **zero clinical notes/PHI**),
   - `ml_artifacts/transformation_logs/transformations_<task>.jsonl` (preprocessing transformation logs),
   - `ml_artifacts/governance/governance_audit.json` (Phase 5B temporal/cohort gatekeeper metrics), and
   - `ml_artifacts/audits/phase_*/*.json` (verification/security audit reports).

### 4.2 Database Migrations (`backend/alembic/versions/`)
1. `20261210_1429_a77f2fb9cb6d_initial_ehr_and_safety_schema_tables.py` (`down_revision=None`): Creates `ehr.patients`, `safety.drug_ingredients`, `ehr.admissions`, `safety.contraindication_rules`, `safety.ddi_rules`, `ehr.clinical_measurements`, `ehr.clinical_notes`, `ehr.diagnoses`, `ehr.medications` with all PKs, FKs, indexes, unique constraints, and `CHECK` constraints.
2. `20261210_1444_ff11cfafec10_add_public_users_table_for_rbac.py` (`down_revision='a77f2fb9cb6d'` — **current `head`**): Creates `public.users` with `role IN ('admin', 'clinician', 'researcher')` (`server_default='researcher'`) and unique indexes on `username` and `email`.

### 4.3 Table Details, Relationships, Constraints & Indexes
- **`ehr.patients`:** PK `subject_id`, `gender`, `dob`, `dod`, `split_group` (indexed, `CHECK split_group IN ('train','val','test')`, `CHECK dod IS NULL OR dod >= dob`).
- **`ehr.admissions`:** PK `hadm_id`, FK `subject_id -> ehr.patients(subject_id) ON DELETE CASCADE`, `admittime`, `dischtime` (`>= admittime`), `deathtime` (`>= admittime`), `mortality_index_time` (`>= admittime`), `mortality_label IN (0,1)`, `readmission_30d_label IN (0,1)`, `competing_death_flag`.
- **`ehr.clinical_measurements`:** `BigInteger` PK `measurement_id` (`Integer` SQLite variant), FK `hadm_id ON DELETE CASCADE`, `itemid`, `category`, `charttime`, `valuenum`, `standardized_value`, `unit`, `is_out_of_range`, `is_missing_flag`; composite indexes `(hadm_id, charttime)` and `(hadm_id, itemid)`.
- **`ehr.clinical_notes`:** `BigInteger` PK `note_id`, FK `hadm_id ON DELETE CASCADE`, `category`, `charttime`, `raw_text`, `cleaned_text`, `is_discharge_summary`; composite index `(hadm_id, charttime)`.
- **`ehr.diagnoses`:** PK `diag_id`, FK `hadm_id ON DELETE CASCADE`, `icd9_code`, `recorded_time`, `is_billing_code`; unique `(hadm_id, icd9_code, is_billing_code)`, index `(hadm_id, recorded_time)`.
- **`ehr.medications`:** `BigInteger` PK `med_id`, FK `hadm_id ON DELETE CASCADE`, FK `ingredient_id -> safety.drug_ingredients(ingredient_id) ON DELETE SET NULL`, `drug_raw`, `dose`, `route`, `starttime`, `stoptime >= starttime`, `is_historical`; index `(hadm_id, starttime)`.
- **`safety.drug_ingredients`:** PK `ingredient_id`, unique indexed `drugbank_id`, `rxnorm_cui`, `name`.
- **`safety.ddi_rules`:** PK `rule_id`, `ingredient_a_id`, `ingredient_b_id` (`ON DELETE RESTRICT`), `CHECK ingredient_a_id <> ingredient_b_id`, `CHECK severity IN ('minor','moderate','major','contraindicated')`, `UNIQUE (ingredient_a_id, ingredient_b_id, source_version)`, index `(ingredient_a_id, ingredient_b_id)`.
- **`safety.contraindication_rules`:** PK `contra_id`, FK `ingredient_id ON DELETE CASCADE`, `CHECK rule_type IN ('allergy','organ_function','dosage','route','indication','contraindication')`, `JSONB condition_spec`, `CHECK severity IN ('minor','moderate','major','contraindicated')`, index `(ingredient_id, rule_type)`.
- **`public.users`:** PK `user_id`, unique `username`, unique `email`, `full_name`, `hashed_password`, `CHECK role IN ('admin','clinician','researcher')`, `is_active`, timestamps.

### 4.4 Entity Relationship Diagram
```mermaid
erDiagram
    PUBLIC_USERS {
        int user_id PK
        varchar username UK
        varchar email UK
        varchar full_name
        varchar hashed_password
        varchar role
        boolean is_active
    }
    EHR_PATIENTS {
        int subject_id PK
        varchar gender
        date dob
        date dod
        varchar split_group
    }
    EHR_ADMISSIONS {
        int hadm_id PK
        int subject_id FK
        timestamptz admittime
        timestamptz dischtime
        timestamptz deathtime
        timestamptz mortality_index_time
        smallint mortality_label
        smallint readmission_30d_label
        boolean competing_death_flag
    }
    EHR_CLINICAL_MEASUREMENTS {
        bigint measurement_id PK
        int hadm_id FK
        int itemid
        varchar category
        timestamptz charttime
        float valuenum
        float standardized_value
        varchar unit
        boolean is_out_of_range
        boolean is_missing_flag
    }
    EHR_CLINICAL_NOTES {
        bigint note_id PK
        int hadm_id FK
        varchar category
        timestamptz charttime
        text raw_text
        text cleaned_text
        boolean is_discharge_summary
    }
    EHR_DIAGNOSES {
        int diag_id PK
        int hadm_id FK
        varchar icd9_code
        timestamptz recorded_time
        boolean is_billing_code
    }
    EHR_MEDICATIONS {
        bigint med_id PK
        int hadm_id FK
        int ingredient_id FK
        varchar drug_raw
        varchar dose
        varchar route
        timestamptz starttime
        timestamptz stoptime
        boolean is_historical
    }
    SAFETY_DRUG_INGREDIENTS {
        int ingredient_id PK
        varchar drugbank_id UK
        varchar rxnorm_cui UK
        varchar name UK
    }
    SAFETY_DDI_RULES {
        int rule_id PK
        int ingredient_a_id FK
        int ingredient_b_id FK
        varchar severity
        text description
        varchar source_version
    }
    SAFETY_CONTRAINDICATION_RULES {
        int contra_id PK
        int ingredient_id FK
        varchar rule_type
        jsonb condition_spec
        varchar severity
        text description
    }

    EHR_PATIENTS ||--o{ EHR_ADMISSIONS : has
    EHR_ADMISSIONS ||--o{ EHR_CLINICAL_MEASUREMENTS : records
    EHR_ADMISSIONS ||--o{ EHR_CLINICAL_NOTES : documents
    EHR_ADMISSIONS ||--o{ EHR_DIAGNOSES : assigns
    EHR_ADMISSIONS ||--o{ EHR_MEDICATIONS : prescribes
    SAFETY_DRUG_INGREDIENTS ||--o{ EHR_MEDICATIONS : normalizes_to
    SAFETY_DRUG_INGREDIENTS ||--o{ SAFETY_DDI_RULES : ingredient_a
    SAFETY_DRUG_INGREDIENTS ||--o{ SAFETY_DDI_RULES : ingredient_b
    SAFETY_DRUG_INGREDIENTS ||--o{ SAFETY_CONTRAINDICATION_RULES : constrains
```

---

## PART 5 — COMPLETE DATA PIPELINE

### 5.1 Clear Separation of Data Categories
1. **Original Real Datasets (`data/raw/mimic_iv/`, `data/raw/mimic_iv_note/`):** **NOT PRESENT locally** (PhysioNet credentialing & DUAs pending). The pipeline never falls back silently from `--source mimic_iv` to synthetic data (`validate_source_isolation`).
2. **MIMIC-III-Shaped Synthetic Fixtures (`data/raw/synthetic/`):** Generated reproducibly by `ml/data_pipeline/synthetic_generator.py` (`generate_synthetic_mimic_dataset()`, `random_seed=42`): `PATIENTS.csv`, `ADMISSIONS.csv`, `CHARTEVENTS.csv`, `LABEVENTS.csv`, `NOTEEVENTS.csv`, `DIAGNOSES_ICD.csv`, `PRESCRIPTIONS.csv` (`SYNTHETIC_TEST_ONLY`). Deliberately seeds `60` patients (`4` underage exclusions -> `56` adults, `66` admissions), multi-admission cases, missing labs (`0.18`), mixed units (`0.25`), post-index leakage trap rows (`0.20`), and edge-case drugs (`SynthUnmappedCompound`). **NOT genuine MIMIC-IV.**
3. **MIMIC-IV-Shaped Synthetic Test Fixtures (In-Test / Validation Only):** Generated dynamically in temporary `pytest` directories (`test_phase5b_pipeline.py`, `ml/evaluation/phase12d_synthetic_validation.py::generate_mimic_iv_shaped_stress_cohort()`) simulating native `hosp/` + `icu/` + optional `note/` layout with `anchor_age`, `anchor_year`, and `stay_id` to verify chunking, age-89+ rules, and sharding without touching protected assets.
4. **Reference Medication Fixtures (`data/reference/`):** `drugbank_ddi_sample.csv` and `contraindications_sample.csv` — illustrative testing fixtures containing `8` `synth_*` ingredients (`synth_warfarin` ID `1` through `synth_ibuprofen` ID `8`); **not licensed DrugBank or RxNorm data**.
5. **External Pretrained Model Weights:** Hugging Face `emilyalsentzer/Bio_ClinicalBERT` downloaded & fine-tuned during Phase 6 (`ml_artifacts/branch_a/<task>/clinical_bert/model_checkpoint/model.safetensors`), originally pre-trained on MIMIC-III clinical notes (disclosed overlap limitation in `docs/leakage_controls.md`).

### 5.2 Stage-by-Stage Pipeline Functions & Files
- **Stage 1 — Ingestion & Chunked Streaming (`ml/data_pipeline/ingestion.py`):**
  - `ingest_clinical_data()` routes `"synthetic"` (`_ingest_synthetic_compat`) vs `"mimic_iv"` (`_ingest_mimic_iv`) into a canonical `ClinicalBundle`.
  - Phase 12B.1 added `_resolve_table_path()` (`.csv` and `.csv.gz`), `_inspect_csv_header()`, `_iter_table_chunks()`, `_stream_table_chunks()`, `_stream_chartevents_table()`, `_stream_labevents_table()`, and `iter_event_table_chunks()` with configurable chunk size (`250,000` default), column projection (`usecols`), `hadm_id`/`itemid` pre-filtering, cross-chunk deduplication, and malformed row tracking.
- **Stage 2 — Cohort & Integrity Validation (`ml/data_pipeline/validation.py`):**
  - `validate_and_build_cohort()` enforces adult cohort (`age >= 18`, respects MIMIC-IV `anchor_age` and caps at `89` with `is_age_89_plus`), verifies FKs (`subject_id`, `hadm_id`), computes missingness summaries (`_compute_missingness_summary`), and sets `competing_death_flag`.
- **Stage 3 — Patient-Level Splitting (`ml/data_pipeline/splitter.py`):**
  - `assign_patient_splits()` deterministically assigns `70%` train / `15%` val / `15%` test strictly at `subject_id` level (`seed=42`). Verified `0` patient/admission overlap (`data/processed/split_summary.json`: train `39` patients/`45` adms, val `8`/`9`, test `9`/`12`).
- **Stage 4 — Temporal Leakage Controls & Prior History (`ml/data_pipeline/temporal_gatekeeper.py`):**
  - `gatekeep_mortality()` (`< admittime + 24h`, blocks `is_discharge_summary=True` and `is_billing_code=True`), `gatekeep_readmission()` (`< dischtime`, drops `competing_death_flag=True` -> `16` admissions excluded leaving `50`), `run_phase5b_governance_pipeline()` writes `ml_artifacts/governance/governance_audit.json`.
  - `_extract_prior_admission_diagnoses()` (disabled by default via `include_prior_admission_diagnoses: false`): when enabled, attaches only diagnoses from `prior.dischtime < current.admittime` (`diagnosis_source="prior_admission_history"`).
- **Stage 5 — Centralized Clinical Mappings & Unit Standardization (`ml/config/clinical_mappings.yaml`, `ml/data_pipeline/item_mapping.py`, `structured_preprocessor.py`):**
  - `_UniqueKeySafeLoader` rejects duplicate YAML item IDs. Hydrates `11` canonical measurements (`heart_rate` `220045`, `systolic_bp` `220179`/`220050`, `respiratory_rate` `220210`, `temperature` `223761`/`223762`, `spo2` `220277`, `creatinine` `50912`, `glucose` `50931`, `sodium` `50983`, `hematocrit` `51221`, `wbc` `51301`, `inr` `51237`).
  - `standardize_and_flag_measurements()` applies affine conversions (`degF -> degC`, `umol/L -> mg/dL`, `mmol/L -> mg/dL`), quarantines `unknown_unit`/`missing_unit`/`unconfigured_itemid`/`missing_value`, and computes `is_out_of_range`.
- **Stage 6 — Modality Preprocessing, Transformation Logging & Partitioned Store (`structured_preprocessor.py`, `text_preprocessor.py`, `medication_normalizer.py`, `transformation_logger.py`, `partitioning.py`, `preprocess.py`, `feature_store_reader.py`):**
  - Structured: `MeasurementFeatureAccumulator` builds `5` aggregations (`last, mean, min, max, count`) × `11` stems + `11` missingness indicators + demographics/ICU/6 comorbidity flags = **93 features** (`schema_hash = 99c5792d113b31d5a69ad81edcecf0af42bfe03c96c1f6be4b6ca0761ef69320`). `fit_structured_transformers()` fits `SimpleImputer(strategy="median")` + `StandardScaler` on `train` split only.
  - Notes: `clean_clinical_note()` preserves clinical negation terms (`no`, `not`, `denies`, etc.) and tokenizes via `Bio_ClinicalBERT` or `DeterministicClinicalTokenizer` into `<=512` token overlapping chunks (`stride=64`).
  - Medications: `normalize_medications()` strips dosage/route tokens and matches reference vocabulary (`mapped`, `unmapped`, `ambiguous`).
  - Phase 12B.3 (`partitioning.py` + `ShardedCsvGzWriter` / `ShardedNoteChunkWriter`): supports memory-bounded batched `csv_gz` sharding (`shard_size_rows=10000`, `12B.3.0`) published atomically with SHA-256 verification and `feature_store_manifest.json`; `feature_store_reader.py` transparently reads both `5C.1.0` CSVs and `12B.3.0` sharded `.csv.gz` with path-traversal guards.
  - `run_pipeline.py`: 6-stage fail-fast CLI orchestrator (`resolve_pipeline_storage_format`, `run_end_to_end_pipeline`, `--validate-only`) writing reports under `ml_artifacts/pipeline_runs/<run_id>/`.

---

## PART 6 — COMPLETE MACHINE LEARNING IMPLEMENTATION

### 6.1 Branch A — Multimodal Clinical Risk Prediction (`v6.1.0`, `ml/branch_a_risk/`)

#### 1. LightGBM Structured Baseline & Patient OOF (`ml/branch_a_risk/lightgbm_model.py`)
- **Research Reference:** Ke et al. (2017), LightGBM gradient-boosted trees; widely used tabular ICU risk baseline.
- **Why Selected:** Fast, handles structured missingness indicators and non-linear physiological thresholds well on tabular EHR aggregates (`93` features).
- **Hyperparameters (`LightGBMConfig`):** `n_estimators=120`, `learning_rate=0.05`, `num_leaves=15`, `max_depth=4`, `min_child_samples=5`, `subsample=0.85`, `colsample_bytree=0.85`, `reg_alpha=0.5`, `reg_lambda=1.0`, class imbalance `scale_pos_weight = n_neg/n_pos`, `deterministic=True`.
- **OOF Mechanism:** `_select_oof_splitter()` applies patient-grouped 5-fold CV (`StratifiedGroupKFold` / `GroupKFold`) over `train` subjects to produce leakage-free `p_GBM` (`lightgbm_oof_train.csv`), then fits final `LGBMClassifier` on full `train` (`lightgbm_model.joblib`).

#### 2. Fine-Tuned `Bio_ClinicalBERT` Note Encoder (`ml/branch_a_risk/clinical_bert_model.py`)
- **Source & Rationale:** Alsentzer et al. (2019), `emilyalsentzer/Bio_ClinicalBERT` pretrained on PubMed + MIMIC-III clinical notes; selected to capture negation-sensitive clinical semantics.
- **Architecture & Pooling:** Base 12-layer BERT (`hidden_size=768`) + linear binary head `Linear(768, 1)` over `uniform_mean_pool(last_hidden_state, attention_mask)`; multi-chunk admissions mean-pooled via `aggregate_chunk_embeddings_to_admissions`.
- **Training (`ClinicalBertConfig`):** `max_length=512`, `chunk_stride=64`, `batch_size=4`, `epochs=2`, **Optimizer:** `AdamW(lr=2e-5, weight_decay=0.01)`, **Loss:** `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`. Uses genuine pretrained checkpoint (`genuine_bio_clinicalbert_trained: true`, `is_smoke_test: false`) fine-tuned on synthetic notes, saved as Hugging Face `model.safetensors` + `clinical_bert_classifier.pt` + `embeddings_{train,val,test}.npz`. *Production inference falls back to `z_t = zeros(768)` if no pre-index note is provided (`missing_note_fallback_used=True`).*

#### 3. Late-Fusion MLP & Validation Calibration (`ml/branch_a_risk/late_fusion_mlp.py`, `calibration.py`)
- **Architecture:** `build_fusion_features()` concatenates `z_f = [x_s; p_GBM; z_t]` (`93 + 1 + 768 = 862` dims). `build_late_fusion_network()` stacks `Linear(862, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 64) -> ReLU -> Dropout(0.25) -> Linear(64, 1)` binary logit.
- **Training (`LateFusionConfig`):** `epochs=40`, `batch_size=16`, **Optimizer:** `Adam(lr=1e-3, weight_decay=1e-4)`, **Loss:** `BCEWithLogitsLoss(pos_weight)`, early checkpoint selection via an internal 80/20 patient-grouped split inside `train` (preserving official `val` solely for calibration).
- **Calibration (`calibration.py`):** `fit_validation_calibrator()` supports Platt scaling (`LogisticRegression(solver="lbfgs")` on log-odds logits) and `IsotonicRegression`; fitted solely on official `val` (`calibrator.joblib`). Status flagged `"experimental_small_sample"` when `val < 20`.

### 6.2 Branch B — Medication Candidate Ranking & Safety (`v7.1.0`, `ml/branch_b_medication/`)

#### 4 & 5. Inductive Heterogeneous GraphSAGE + BPR (`graph_builder.py`, `graphsage_bpr.py`)
- **Research References:** Hamilton et al. (2017), *Inductive Representation Learning on Large Graphs* (GraphSAGE); Rendle et al. (2009), *BPR: Bayesian Personalized Ranking from Implicit Feedback*.
- **Why Selected:** Hospital encounters constantly introduce previously unseen patients; `SAGEConv` learns aggregation weights (`mean` pooling over neighbor features) allowing `build_inductive_patient_subgraph()` to score unseen patients without retraining, while BPR directly optimizes pairwise ranking of observed therapies over unobserved candidates.
- **Graph Schema (`HeteroData`):**
  - Nodes: `patient` (`x` dim=4: normalized `age/89`, `has_icu`, `creatinine_norm`, `glucose_norm`), `diagnosis` (learned `nn.Embedding(7, 64)`), `medication` (learned `nn.Embedding(8, 64)`).
  - Relations (`_HeteroSageLayer` bidirectional message passing across 6 `SAGEConv` operators + 3 self linear projections): `(patient, has_diagnosis, diagnosis)`, `(patient, received_medication, medication)`, `(diagnosis, associated_with, medication)`. Train-only `diagnosis` vocab & `diagnosis->medication` statistics; held-out target prescriptions masked during inference (`target_medication_edges_masked=True`).
- **Hyperparameters, Optimizer & Loss (`GraphSageBprConfig`):** `num_layers=2`, `hidden_dim=64`, `embedding_dim=64`, `dropout=0.2`, `epochs=80`, `negatives_per_positive=2`, **Optimizer:** `Adam(lr=5e-3, weight_decay=1e-4)`, **Loss:** `bpr_pairwise_loss(pos_scores, neg_scores) = -mean(log(sigmoid(h_u^T h_i - h_u^T h_j)))`. Saved checkpoint: `ml_artifacts/branch_b/graphsage_bpr.pt` (`best_val_bpr_loss = 0.41583` from `0.693012` initial loss).

#### 6. Deterministic Safety Screener (`ml/branch_b_medication/safety_screener.py`)
- Completely **non-ML, deterministic** rule evaluator checking DB ORM tables (`safety.*`) or synthetic CSV fixtures (`data/reference/*`). Details in **Part 7**.

### 6.3 Actual Observed Synthetic Evaluation Metrics (`ml_artifacts/evaluations/`)
> **IMPORTANT:** All metrics below were computed on **small synthetic test cohorts** and validate pipeline math/mechanics only—NOT clinical utility.

| Model / Experiment (Synthetic Test Split) | Sample Size | AUROC | AUPRC | Brier Score | F1 (@0.5) | Notes |
|---|---|---|---|---|---|---|
| **Mortality — LightGBM only** (`mortality_metrics.json`) | 12 (3+, 9-) | `0.8148` | `0.7917` | `0.1409` | `0.6667` | Val AUROC `0.3571` (`n=9`) |
| **Mortality — Bio_ClinicalBERT only** | 12 (3+, 9-) | `0.4074` | `0.2695` | `0.2303` | `0.0` | Genuine pretrained weights fine-tuned on synthetic notes |
| **Mortality — Late-Fusion MLP (Raw)** | 12 (3+, 9-) | `0.5185` | `0.3619` | `0.2202` | `0.0` | Val Brier `0.2429` |
| **Mortality — Late-Fusion Calibrated (Platt)** | 12 (3+, 9-) | `0.5185` | `0.3619` | `0.1884` | `0.0` | `experimental_small_sample`; Val Brier improved `0.2429 -> 0.1727` |
| **Readmission 30d — LightGBM only** (`readmission_metrics.json`) | 9 (3+, 6-) | `0.3333` | `0.3278` | `0.3397` | `0.0` | Small `n=9` synthetic cohort |
| **Readmission 30d — Bio_ClinicalBERT only** | 9 (3+, 6-) | `0.5556` | `0.5873` | `0.2412` | `0.4000` | Val `n=7` (`pos=1`, `neg=6`) |
| **Readmission 30d — Late-Fusion Calibrated (Platt)** | 9 (3+, 6-) | `0.5556` | `0.5000` | `0.2615` | `0.0` | Val Brier improved `0.1438 -> 0.1191` |

- **Branch B Synthetic Ranking (`medication_ranking_metrics.json`, `n=8` test admissions):**
  - **Raw GraphSAGE + BPR Top-5:** `Precision@5 = 0.2000`, `Recall@5 = 0.8125`, `NDCG@5 = 0.4575`, `MRR = 0.3762`, `Jaccard@5 = 0.1958`, `F1@5 = 0.3155`, **`ddi_rate_vs_active = 0.075` (3/40)**, `ddi_rate_intra_topk_pairs = 0.300` (24/80).
  - **Post-Safety Eligible Only:** `Precision@5 = 0.1875`, `Recall@5 = 0.5000`, `NDCG@5 = 0.3914`, `MRR = 0.4167`, **`ddi_rate_vs_active = 0.000` (0/26)**, `ddi_rate_intra_topk_pairs = 0.212` (7/33).
  - **Seeded Safety Detection (`safety_screening_results.json`):** `8/8` synthetic safety cases passed (`1.0` detection accuracy across DDI, organ function, allergy, CKD indication, unresolved missing allergy, and `not_found` eligible disclaimer).

---

## PART 7 — COMPLETE MEDICATION DECISION SUPPORT

1. **Input & Context Assembly:** Clinician provides `PatientClinicalInput` (`age_at_admission`, pre-index `vitals_and_labs` e.g., creatinine/INR/glucose, `pre_index_diagnoses`, `historical_medications`, `active_ingredient_ids`, `known_allergy_classes`, `candidate_dose_mg`, `candidate_route`). Schema rejects any post-index `recorded_time` or `starttime`.
2. **Inductive Graph Scoring (`ml/branch_b_medication/graph_builder.py`, `graphsage_bpr.py`):**
   - `build_inductive_patient_subgraph()` dynamically builds a temporary patient node `0` encoding `[age/89, has_icu, creatinine_norm, glucose_norm]` connected to known train diagnosis/medication vocabulary nodes—**zero test retraining**.
   - `predict_for_unseen_patient()` runs `HeteroGraphSAGEBPR.encode()` and scores every normalized candidate `s_i = h_patient^T h_med[i]`. Historical active meds can optionally be filtered or retained as active context.
3. **Deterministic Safety Screening (`ml/branch_b_medication/safety_screener.py`):**
   - **Strictly rule-based (0% ML).** Loaded via `SafetyScreener.from_db_session(db)` (tables `safety.drug_ingredients`, `safety.ddi_rules`, `safety.contraindication_rules`) or in `auto` mode falling back to `SafetyScreener.from_synthetic_reference_csvs()` when DB safety rules are empty.
   - `screen_ddi()` checks sorted unordered pairs `(min_id, max_id)` between each candidate and patient `active_ingredient_ids`. If `active_ingredient_ids is None`, DDI status returns `unresolved` (never assumes clean).
   - `screen_contraindications()` evaluates `allergy`, `organ_function` (e.g., `creatinine > 1.8`, `inr > 3.5`), `dosage` (`max_dose_mg`), `route` (`allowed_routes`), `indication`, and `contraindication` (`icd_prefixes` e.g., CKD `585`). Missing clinical parameters (`labs`, `known_allergy_classes`, `candidate_dose_mg`, `candidate_route`) yield `unresolved`.
4. **Hard Exclusion & Clinician Review Grouping (`screen_candidate()`):**
   - **`eligible_candidates`:** Both DDI and contraindications `not_found`, all required inputs present; still attaches `"No interaction found in reference database; does not guarantee safety."`
   - **`flagged_candidates`:** `flagged_excluded_severe` (`major` or `contraindicated` severity — excluded from eligible set) or `flagged_caution` (`minor` or `moderate`).
   - **`unresolved_candidates`:** Missing clinical values prevent verifying safety; treated as non-eligible.
   - Every response returns `output_label = "Medication Candidates (For Clinician Review)"` (`MEDICATION_REVIEW_LABEL` / `CANDIDATE_OUTPUT_LABEL`) and has **no prescribe or override endpoint anywhere in backend or UI**.

---

## PART 8 — EXPLAINABLE AI IMPLEMENTATION

| Component & File Path | Technique & Target Model | Output Generated | Storage & API Flow | Verification Evidence (`phase8_xai_evaluation.json`) |
|---|---|---|---|---|
| **SHAP (`ml/explainability/shap_explainer.py`)** | `shap.TreeExplainer` over saved Branch A `LightGBM` (`LGBMClassifier`) for mortality & readmission | Global `mean_abs_shap` / `mean_signed_shap` on train; top-K local additive feature attributions (`standardized_feature_value`, `shap_value`, `direction`) | `ml_artifacts/explainability/shap/<task>/`; served via `POST /api/v1/xai/shap` & `decision-support/assess` | `prediction_invariance_max_diff = 0.0`, `reproducibility_max_diff = 0.0`, `max_local_additivity_error <= 2.22e-15` |
| **Integrated Gradients (`ml/explainability/integrated_gradients.py`)** | `captum.attr.LayerIntegratedGradients` on fine-tuned `Bio_ClinicalBERT` `word_embeddings` (`[PAD]` baseline for body tokens) | Aggregated WordPiece-merged token attributions (`_merge_wordpiece_attributions`), `convergence_delta`, `predicted_p_text` | `ml_artifacts/explainability/integrated_gradients/<task>/`; served via `POST /api/v1/xai/integrated-gradients` | Mean convergence delta `0.0191` (mortality, `n=12`) & `0.0115` (readmission, `n=9`); `top5_token_step_stability_jaccard = 1.0`; raw notes omitted (`redact_sensitive_token_sequence`) |
| **Hetero GNNExplainer (`ml/explainability/gnn_explainer.py`)** | Soft-mask gradient optimization (`_weighted_sage_forward`, `_masked_encode_score`) over GraphSAGE + BPR keeping target med edges masked | Edge relation importances (`top_graph_relationships`), patient node feature importances, invariance check, paired with untouched `SafetyScreener` output | `ml_artifacts/explainability/gnn_explainer/`; served via `POST /api/v1/xai/gnn-explainer` | `n=9` test admissions; `prediction_invariance_max_diff = 0.0`, `mean_top_edge_deletion_delta = 3.619`, `reproducibility_cosine_similarity = 1.0`, **`safety_decisions_invariant = true`**, **`overridden_by_xai = false`** |
| **Unified Report (`ml/explainability/unified_report.py`)** | Orchestrates separated Section A (Risk: SHAP + IG) & Section B (Meds: GNNExplainer + Safety) per admission | 9 patient JSON reports + index; runtime `POST /api/v1/xai/unified` | `ml_artifacts/explainability/patient_reports/` | Explicitly verified in `test_phase8_unified_and_evaluation.py` and `ClinicalWorkflows.test.jsx` |

**Model Connection Verification:** Every XAI endpoint invokes `clinical_ml_service.py` using the live `ModelRegistry` singleton models on the current patient tensor/graph—none are hardcoded mock explanations. All explanations remain strictly post-hoc and never feed back into predictions or safety decisions.

---

## PART 9 — COMPLETE FRONTEND IMPLEMENTATION

### 9.1 Architecture, Routing & State Management
- **Root (`frontend/src/App.jsx`):** `AuthProvider` -> `ClinicalSessionProvider` -> `BrowserRouter` -> `AppRoutes` protecting 12 clinical/governance routes inside `<ProtectedRoute><Layout /></ProtectedRoute>` plus admin-gated `/admin/users` (`allowedRoles={['admin']}`).
- **API Client (`frontend/src/api/client.js`, `services.js`):** Axios instance attaching `Bearer` JWT from `sessionStorage` and broadcasting `medicortex:unauthorized` on HTTP `401` to trigger session cleanup. `services.js` exports `13` typed API service objects spanning every FastAPI module.
- **State Discipline (`context/AuthContext.jsx`, `context/ClinicalSessionContext.jsx`):** Auth state persists token + user metadata in `sessionStorage` verified against `GET /api/v1/auth/me`. Clinical inputs, notes, and assessment outputs (`patientDraft`, `lastRiskResult`, `lastMedResult`, `lastXaiResult`, `lastUnifiedResult`, `sessionAssessments`) stay **strictly in React memory**—never written to `localStorage`, `sessionStorage`, or URL query strings.
- **Styling (`frontend/src/index.css`):** Tailwind CSS v4 with `#f6f8fc` canvas, `#172554` dark navy sidebar/auth brand panels, `#4f46e5` indigo primary CTAs, teal accents, rounded white cards (`rounded-2xl`), tabular numeric alignment, and responsive desktop/tablet/mobile drawer layout (`Layout.jsx`).

### 9.2 Components & Pages Catalog
| File Path | Role / Route | Purpose, Interactions & API Dependencies |
|---|---|---|
| `components/Layout.jsx` | App Shell | 3-group clinician sidebar (`Workspace`, `Clinical Intelligence`, `Settings & Activity`), mobile drawer, user badge, `Logout`, compact `DisclaimerBanner` |
| `components/ProtectedRoute.jsx` | Auth/RBAC Guard | Blocks unauthenticated access (`/login`) and restricts `admin` routes with `Access Restricted` alert |
| `components/DisclaimerBanner.jsx` | Safety & Errors | Exports compact `DisclaimerBanner` (synthetic/non-validated notice), `MissingInfoAlert`, `ErrorAlert` (`role="alert"`) |
| `components/StatusBadge.jsx` | Status Pills | Color-coded semantic badges (`eligible`, `flagged_excluded_severe`, `flagged_caution`, `unresolved`, `not_found`, `ok`, `primary`) |
| `components/RiskResultsView.jsx` | Shared Risk UI | Calibrated mortality/readmission KPI cards, risk tier badges, confidence & limitations, Recharts comparison bar chart, expandable schema provenance |
| `components/MedicationCandidatesView.jsx` | Shared Med UI | `"Medication Candidates (For Clinician Review)"` split into Eligible, Flagged, Unresolved cards; displays DDI disclaimer & missing-info warnings; zero prescribe buttons |
| `components/XaiVisualizers.jsx` | Shared XAI UI | Exports `ShapChart`, `IntegratedGradientsView` (PHI-safe token chips + Recharts horizontal bars), `GnnExplainerView` (edge chart + `overridden_by_xai: false` banner) |
| `pages/LoginPage.jsx` | `/login` | Split-screen sign-in (`Welcome Back`), calls `authService.login`, shows 3 user-friendly clinical feature cards |
| `pages/RegisterPage.jsx` | `/register` | Public researcher account creation (`authService.register`), displays Researcher role confirmation & redirects to `/login` |
| `pages/DashboardPage.jsx` | `/` | KPI telemetry (`health`, `models/status`, `patients`, `safety/*`, `predictions/history`), Recharts risk overview chart, model readiness, session activity table |
| `pages/PatientsPage.jsx` | `/patients` | De-identified EHR patient directory (`listPatients`, `getPatient` lookup, clinician/admin `createPatient`) |
| `pages/PatientAssessmentPage.jsx` | `/assessment` | Structured vitals/labs form (11 canonical fields + clear button), ICD diagnoses, active ingredients, allergies, historical meds, pre-index note, `POST /clinical-inputs/validate` |
| `pages/RiskPredictionPage.jsx` | `/risk` | Outcome scope selector (`both`/`mortality`/`readmission_30d`), clinical note toggle, executes `/api/v1/risk/*`, renders `RiskResultsView` |
| `pages/MedicationSafetyPage.jsx` | `/medications` | Toggle between candidate ranking + safety (`/cdss/medications/recommend`) and direct safety check (`/cdss/safety/screen`) with rule source mode |
| `pages/ExplainabilityPage.jsx` | `/xai` | 4-tab workbench (`Structured Risk Factors`, `Clinical Note Highlights`, `Medication Ranking Drivers`, `Combined Insights`) calling `/api/v1/xai/*` |
| `pages/UnifiedCdssPage.jsx` | `/decision-support` | Executes `POST /api/v1/decision-support/assess` and displays combined Risk + Medication Review + Separated XAI report |
| `pages/RagAssistantPage.jsx` | `/rag` | `Clinical Knowledge Assistant` (`Search Knowledge`) translating raw file paths into readable titles, tucking chunk counts/paths/similarity into `Advanced Details`, distinguishing synthetic safety refs from system docs |
| `pages/PredictionHistoryPage.jsx` | `/history` | Paginated anonymized assessment ledger (`GET /api/v1/predictions/history`) |
| `pages/ModelInfoPage.jsx` | `/models` | Centralized research provenance hub (`GET /api/v1/models/metadata` + `/decision-support/models/status`): algorithm specs, SHA-256 schema hash, BERT weights status, limitations |
| `pages/ProfileSettingsPage.jsx` | `/profile` | Authenticated user identity/role summary, session privacy summary, `Sign Out` |
| `pages/AdminUsersPage.jsx` | `/admin/users` | Admin-only user creation with explicit role & active/inactive toggle (`usersService`) |


---

## PART 10 — SECURITY AND PRIVACY AUDIT

### 10.1 Verified Security & Privacy Controls
- **Password Storage (`backend/app/core/security.py`):** Salted `bcrypt` via `passlib.context.CryptContext`; `User.__repr__` and `UserResponse` exclude `hashed_password`.
- **JWT Token Governance (`security.py`, `config.py`):** HS256 signed tokens (`pyjwt`) requiring `exp`, `sub`, `role`, and `type == "access"`. Fails closed (`JwtConfigurationError -> 503` / `ValueError`) if `JWT_SECRET_KEY` is missing or contains `CHANGE_ME`.
- **RBAC Enforcement (`backend/app/api/deps.py`, `auth_service.py`):** Public `POST /api/v1/auth/register` (`RegisterRequest`) hardcodes `role = UserRole.RESEARCHER` (`admin`/`clinician` cannot self-register). Inactive users receive `403`. Write routes on EHR data require `require_clinical_writer` (`admin`/`clinician`); `/users` & `/safety` writes require `require_admin`.
- **Input & Leakage Validation (`schemas/clinical_support.py`, `clinical_ml_service.py`):** `ConfigDict(extra="forbid")` prevents mass assignment; numeric clinical bounds, adult `age >= 18`, `< prediction_index_time` cutoff, and billing/discharge-summary blocking raise `422`. SQL queries use parameterized SQLAlchemy ORM (`SELECT 1`, `:param`).
- **PHI & Secret Redaction (`logging_config.py`, `integrated_gradients.py`, `prediction_history_service.py`):** `SensitiveDataRedactionFilter` scrubs DB URIs, Bearer tokens, secret keys, and raw clinical note fields across loggers. Prediction history JSONL omits all raw notes and identifiers; IG redacts SSN/MRN/phone patterns.
- **Offline RAG Defenses (`ml/rag_knowledge/{ingestor,retriever}.py`):** Strictly allowlists project documentation & synthetic reference CSVs/YAMLs; rejects `data/raw/`, `mimic_iv`, `.env`, and path traversal; blocks prompt-injection phrases (`ignore previous instructions`, `reveal jwt`, `execute sql`, `<system>`) and scrubs SSN/MRN patterns.
- **Container & Nginx Hardening (`docker-compose.yml`, `backend/Dockerfile`, `frontend/nginx.conf`):** Non-root `appuser` inside backend container, `init: true`, `no-new-privileges:true`, `:ro` bind mounts for `ml_artifacts`, `data/reference`, `data/processed`, and `data/processed_versions`. Nginx sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy`, and `client_max_body_size 10m`.
- **Rate Limiting (`backend/app/core/rate_limit.py`):** Per-client/scope sliding-window dependency returning `429` + `Retry-After` on risk, validation, CDSS, XAI, decision-support, and RAG endpoints.

### 10.2 Identified Security Gaps / Missing Controls (Honest Findings)
1. **No TLS/HTTPS Termination in Local Stack:** Nginx listens plaintext HTTP on port 80; public deployment requires reverse-proxy TLS termination (e.g., Let's Encrypt / cloud ALB) and `HSTS`.
2. **In-Memory Single-Worker Rate Limiter:** `SlidingWindowRateLimiter` uses process-local `deque` state; horizontal multi-worker/container deployments would require Redis-backed shared rate limiting.
3. **Auth Token Persistence in `sessionStorage` + No Token Revocation:** `frontend/src/api/client.js` stores JWTs in `window.sessionStorage` (more isolated than `localStorage`, yet readable by XSS if introduced) without `HttpOnly; Secure; SameSite` cookies or a server-side token blocklist/refresh rotation.
4. **No Dedicated PostgreSQL `audit` Schema:** Audit logs live in JSONL/JSON files rather than tamper-evident/append-only PostgreSQL `audit` tables (fine for local single-host research prototype, insufficient for multi-node HIPAA audit trails).
5. **External WAN Dependency Blocker:** Backend Docker build timed out locally due to network throttling; full container runtime penetration testing was blocked locally.

---

## PART 11 — TESTING AND QUALITY ASSURANCE

### 11.1 Verified Live Checks Executed in This Audit Session
| Check | Scope & Command | Result (Directly Observed) |
|---|---|---|
| **Python Unit Suite** | `.venv312\Scripts\pytest.exe tests/unit -q` | **98 passed, 0 failed, 6 warnings** (`174.98s`) across 34 unit test files using isolated `tmp_path` fixtures (`conftest.py`) |
| **Frontend Vitest Suite** | `npm --prefix frontend test` (`vitest run`) | **4 test files passed, 15 tests passed, 0 failed** (`Phase13Pages.test.jsx` 3/3, `FrontendVerification.test.jsx` 3/3, `ClinicalWorkflows.test.jsx` 4/4, `AuthAndNavigation.test.jsx` 5/5) against mocked `apiClient` |
| **Frontend Linter** | `npm --prefix frontend run lint` (`oxlint`) | **0 errors**, 7 pre-existing warnings (`set-state-in-effect`, `only-export-components`) across 34 files |
| **Frontend Production Build** | `npm --prefix frontend run build` (`vite build`) | **Succeeded cleanly in `1.25s`** (`dist/index.html`, CSS `44.62 kB`, JS `917.25 kB`) |
| **Sandbox DB Check** | `.venv312\Scripts\alembic.exe -c backend\alembic.ini current` | **NOT VERIFIED in sandbox** (`psycopg.OperationalError: Connection timed out` to `127.0.0.1:5432` due to terminal sandbox network isolation; host PG verified in Phase 13/14) |

### 11.2 Additional Checks Documented in Project Reports (`docs/`)
- **Full Python Suite (`tests/unit` + `tests/integration`):** Total codebase contains **117 test functions** (`98` unit + `19` integration across `7` integration files, `0` standalone `tests/e2e/`). `docs/phase13_completion_report.md` recorded **116/116** (pre-`test_phase13_apis.py` split or 117 post-patch) passing against live host PostgreSQL `18.7`; `tests/integration` was not re-executed inside the sandboxed terminal because loopback TCP to PG 5432 is sandbox-blocked.
- **Type Checking:** No TypeScript compilation (`tsc --noEmit`) is enforced because `frontend/src` consists of `.jsx` JavaScript modules (`oxlint` covers JS/React linting).
- **Dependency & Vulnerability Audits (`docs/phase12g_final_engineering_report.md`, `docs/phase13_completion_report.md`, `ml_artifacts/audits/phase_12g/`):**
  - Initial `pip-audit` flagged `3` advisories in `setuptools 78.1.0`; remediated to `setuptools 84.2.1` (`pip_audit_post_remediation.json`: **0 vulnerabilities**; `pip check`: clean; `torch 2.15.0+cpu` checked `{}` via OSV).
  - `npm --prefix frontend audit --audit-level=moderate`: **0 vulnerabilities**.
  - `docker compose --env-file .env.example config -q`: exit code `0`.
  - Baseline integrity (`ml_artifacts/audits/phase_12b_part3/baseline_inventory.json`): **141/141** protected hashes verified (`docs/phase13_completion_report.md`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Three jobs (`backend-unit-tests` -> `pytest tests/unit -v`, `frontend-ci` -> lint + test + build, `compose-validation` -> `docker compose config -q`). **Remote GitHub execution status:** `NOT VERIFIED` / pending push (`docs/phase13_completion_report.md`).

---

## PART 12 — DOCKER, DEPLOYMENT AND OPERATIONS

- **Docker Compose Topology (`docker-compose.yml`):**
  - `postgres` (`postgres:18-alpine`): Mounts persistent volume `postgres_data` + `docker/postgres/init-schemas.sql` (`ehr`, `safety`), healthchecked via `pg_isready`.
  - `backend` (`backend/Dockerfile`): Built from `python:3.12-slim` + `libgomp1` (for LightGBM) + `curl`, installs CPU `torch>=2.4.0`, `backend/requirements.txt`, `ml/requirements-phase8.txt`, creates non-root `appuser`, runs `alembic -c backend/alembic.ini upgrade head && exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`, mounts `ml_artifacts`, `data/reference`, `data/processed`, and `data/processed_versions` read-only (`:ro`).
  - `frontend` (`frontend/Dockerfile`): Multi-stage `node:24-alpine` build -> `nginx:1.27-alpine` serving SPA on port `80` (`5173:80`) and proxying `/api/` -> `http://backend:8000/api/`.
- **Deployment Status Distinction:**
  - **Local Non-Container Dev Workflow:** Verified functional (`.venv312` Uvicorn on `127.0.0.1:8000` + Vite `5173` `/api` proxy + PostgreSQL `18.7`, documented in `docs/local_demo_guide.md`).
  - **Containerized Build & Compose:** `medicortex-ai-frontend:latest` (`74.8 MB`) built & verified live; isolated PG `18.7` backup/restore verified (`46,581` bytes `.dump`); **`backend` Docker image build and full 3-service `docker compose up` are BLOCKED locally by external WAN bandwidth/APT timeouts**.
  - **Public Deployment:** **NOT EXECUTED / NO-GO** (explicitly prohibited & unhardened for internet exposure without TLS, secret vault, and real clinical governance).

---

## PART 13 — COMPLETE DEVELOPMENT PHASE HISTORY

| Phase | Name | Objective | Key Implemented Features & Representative Files | Key Tests & Results | Status & Remaining Limitations |
|---|---|---|---|---|---|
| **1–3** | Setup, FastAPI Core, ORM & Alembic | Workspace, FastAPI `/health`, SQLAlchemy 2.x schemas & migrations | `backend/app/{main.py,core/*}`, `models/{ehr,safety}.py`, migration `a77f2fb9cb6d` | `test_orm_models.py` (4 unit pass), `test_db_constraints.py` (3 integ in PG) | **Completed**; PG loopback blocked in sandbox |
| **4** | Auth, RBAC & Clinical CRUD APIs | JWT auth, bcrypt, 3 roles, EHR/Safety endpoints | `security.py`, `deps.py`, `models/user.py`, migration `ff11cfafec10`, CRUD routers | `test_security_rbac.py` (4), `test_phase4_apis.py` (4 integ) | **Completed**; `public.users` requires admin for privileged roles |
| **5A** | Core Setup & Synthetic Fixtures | Config & synthetic data fixtures | `pipeline_config.yaml`, `synthetic_generator.py`, `data/raw/synthetic/`, `data/reference/` | `test_synthetic_generator.py` (3 unit pass) | **Completed**; synthetic testing data only |
| **5B** | Ingestion, Cohort Governance & Gatekeeper | MIMIC-IV/synthetic ingestion, 70/15/15 split, `< index_time` cutoff | `ingestion.py`, `validation.py`, `splitter.py`, `temporal_gatekeeper.py` | `test_ingestion.py` (3), `test_validation.py` (1), `test_splitter.py` (2), `test_temporal_gatekeeper.py` (2), `test_phase5b_pipeline.py` | **Completed**; real MIMIC-IV pending PhysioNet |
| **5C** | Modality Preprocessing & Feature Store | Structured 93 features, notes 512-chunks, med normalization | `structured_preprocessor.py`, `text_preprocessor.py`, `medication_normalizer.py`, `preprocess.py` | `test_preprocessing.py` (5 unit pass) | **Completed** (`5C.1.0`); Phase 5C offline tokenizer fallback used pre-Phase 6 |
| **5D** | Pipeline Orchestrator | 6-stage fail-fast CLI + SHA-256 artifact manifests | `run_pipeline.py`, `ml_artifacts/pipeline_runs/*` | `test_pipeline_orchestrator.py` (4 unit pass) | **Completed** |
| **6** | Branch A Multimodal Risk & Calibration | LightGBM OOF + genuine Bio_ClinicalBERT + Late-Fusion MLP + Platt | `ml/branch_a_risk/*`, `ml_artifacts/branch_a/*`, `evaluate_risk.py` | `test_lightgbm_model.py` (3), `test_clinical_bert_model.py` (4), `test_late_fusion_mlp.py` (2), `test_calibration.py` (3), `test_risk_evaluation.py` (3) | **Completed** (`6.1.0`); small synthetic sample (`n=9`/`12` test) |
| **7** | Branch B Medication GraphSAGE + Safety | Inductive Hetero GraphSAGE+BPR + Deterministic SafetyScreener | `ml/branch_b_medication/*`, `ml_artifacts/branch_b/*`, `evaluate_meds.py` | `test_graph_builder.py` (3), `test_graphsage_bpr.py` (2), `test_safety_screener.py` (2), `test_medication_pipeline.py` (1), `test_medication_evaluation.py` (2) | **Completed** (`7.1.0`); synthetic rules only |
| **8** | Explainable AI (XAI) | TreeSHAP, Captum IG, GNNExplainer, Unified patient reports | `ml/explainability/*`, `evaluate_phase8.py`, `ml_artifacts/explainability/*` | `test_shap_explainer.py`, `test_integrated_gradients.py`, `test_gnn_explainer.py`, `test_phase8_unified_and_evaluation.py` | **Completed** (`8.1.0`); `max_diff=0.0`, `overridden_by_xai=false` |
| **9** | FastAPI ML/Safety/XAI/CDSS APIs | Singleton `ModelRegistry`, `/risk`, `/cdss`, `/xai`, `/decision-support`, rate limits | `model_registry.py`, `clinical_ml_service.py`, `schemas/clinical_support.py`, `rate_limit.py` | `test_phase9_model_registry_and_schemas.py` (3), `test_phase9_cdss_apis.py` (3 integ) | **Completed** |
| **10** | React + Vite + Tailwind Frontend | Responsive clinician SPA + JWT + Recharts visualizations | `frontend/src/*` (pages, components, contexts, API client) | Baseline 12 Vitest tests (`AuthAndNavigation`, `ClinicalWorkflows`, `FrontendVerification`) | **Completed** (expanded & refined later) |
| **11** | Container Config, Security & Benchmark | Dockerfiles, Compose, Nginx, E2E security suite | `docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile`, `nginx.conf` | `test_phase11_e2e_security.py` (3 integ) | **Completed** (container specs ready) |
| **12A** | MIMIC-IV Access & Readiness | Checklists, schema mapping, RAM/disk sizing | `docs/mimic_iv_{access_readiness_checklist,governance_and_scale_spec,source_to_target_mapping}.md` | Verified `294.64 GB` disk headroom | **Docs Complete; PhysioNet PENDING** |
| **12B (1–3)** | Chunked Ingestion, Clinical Mappings & Partitioned `csv_gz` Store | `.csv.gz` chunk streaming, `clinical_mappings.yaml`, streaming logs, prior-admission ICD (`false` default), `12B.3.0` sharding | `ingestion.py`, `clinical_mappings.yaml`, `item_mapping.py`, `transformation_logger.py`, `partitioning.py`, `feature_store_reader.py`, `baseline_inventory.json` | `test_chunked_ingestion.py` (5), `test_clinical_item_mappings.py` (4), `test_transformation_logger.py` (2), `test_prior_admission_diagnoses.py` (4), `test_partitioned_preprocessing.py` (3), `test_feature_store_readers.py` (3) | **Completed** (PyArrow skipped; `csv_gz` active) |
| **12C–12E** | Preflight, Stress Validation & Recovery | Source/dir isolation, 12D stress/tamper/recovery suite, log redaction, backup/restore script | `phase12d_synthetic_validation.py`, `logging_config.py`, `db_backup_restore.py` | `test_phase12c_preflight.py` (3), `test_phase12d_*` (7), `test_phase12e_logging_security.py` (3) | **Completed** |
| **12F–12G** | Release Audit, CVE Fix & Freeze | `pip-audit` (`setuptools 84.2.1`), `npm audit`, frontend Docker build, isolated PG dump/restore | `ml_artifacts/audits/phase_12{f,g}/*`, `docs/phase12g_*.md`, `release_checklist.md` | `0` Python CVEs, `0` npm CVEs, `141/141` hashes intact | **CONDITIONAL GO**; backend Docker build WAN-blocked |
| **13 (13A–13J)** | Provenance, History, Offline RAG & CI | `/models/metadata`, `/predictions/history`, offline TF-IDF+SVD RAG, `/patients`+`/rag`+`/history`+`/models`+`/profile` UI, GitHub Actions CI fixes, benchmarks | `ml/rag_knowledge/*`, `predictions.py`, `rag.py`, `models_metadata.py`, `.github/workflows/ci.yml`, `phase13_benchmark.py` | `116` Python tests & `15/15` Vitest reported in `phase13_completion_report.md` (currently `98` unit passing + `15/15` UI + `oxlint` 0 errors + `vite build` pass) | **Completed**; remote GitHub CI run pending push |
| **14 & UI Refinement** | Local Demo Verification & SaaS Clinician Redesign | Live local API/Vite/PG18 verification (`local_demo_guide.md`), SaaS navy/indigo/teal redesign & clinician-friendly copy refactor | `docs/local_demo_guide.md`, `docs/phase14_local_demo_completion_report.md`, `frontend/src/*` (`23` modified files) | `15/15` Vitest pass, `oxlint` 0 errors, `vite build` pass (`1.25s`), live `tests/unit` `98 passed` | **Local Interactive Ready**; Chrome DevTools screenshot capture blocked |

---

## PART 14 — COMPLETE FILE-BY-FILE PROJECT MAP

### 14.1 Categorized Project Tree (Relevant Source, Config, Tests & Docs)
```text
Medicortex-AI/
├── .github/workflows/ci.yml
├── .env.example
├── docker-compose.yml
├── pyproject.toml
├── README.md
├── backend/
│   ├── alembic.ini & alembic/{env.py, versions/{a77f2fb9cb6d, ff11cfafec10}.py}
│   ├── Dockerfile & requirements.txt
│   └── app/
│       ├── main.py
│       ├── core/{config,database,logging_config,rate_limit,security}.py
│       ├── models/{ehr,safety,user,__init__}.py
│       ├── schemas/{admission,auth,clinical_measurement,clinical_note,clinical_support,common,diagnosis,medication,patient,prediction_history,rag,safety,user}.py
│       ├── services/{admission_service,auth_service,clinical_ml_service,clinical_record_service,exceptions,model_registry,patient_service,prediction_history_service,safety_service,user_service}.py
│       └── api/{deps.py, v1/{router,admissions,auth,clinical_measurements,clinical_notes,clinical_validation,decision_support,diagnoses,explainability,health,medications,medication_cdss,models_metadata,patients,predictions,rag,risk_prediction,safety,users}.py}
├── ml/
│   ├── requirements-{core,branch-a,branch-b,phase8,ml}.txt
│   ├── config/{clinical_mappings,pipeline_config,preprocessing_config}.yaml
│   ├── data_pipeline/{synthetic_generator,ingestion,item_mapping,validation,splitter,temporal_gatekeeper,structured_preprocessor,text_preprocessor,medication_normalizer,transformation_logger,partitioning,feature_store_reader,preprocess,run_pipeline}.py
│   ├── branch_a_risk/{config,data_loader,lightgbm_model,clinical_bert_model,late_fusion_mlp,calibration,inference,run_branch_a}.py
│   ├── branch_b_medication/{config,graph_builder,graphsage_bpr,safety_screener,pipeline}.py
│   ├── explainability/{config,shap_explainer,integrated_gradients,gnn_explainer,unified_report}.py
│   ├── evaluation/{evaluate_risk,evaluate_meds,evaluate_phase8,phase12d_synthetic_validation,phase13_benchmark}.py
│   └── rag_knowledge/{ingestor,vector_store,retriever}.py
├── frontend/
│   ├── Dockerfile, nginx.conf, package.json, vite.config.js, index.html, .oxlintrc.json
│   └── src/
│       ├── App.jsx, main.jsx, index.css, setupTests.js
│       ├── api/{client,services}.js
│       ├── context/{AuthContext,ClinicalSessionContext}.jsx
│       ├── utils/clinicalDefaults.js
│       ├── components/{Layout,ProtectedRoute,DisclaimerBanner,StatusBadge,RiskResultsView,MedicationCandidatesView,XaiVisualizers}.jsx
│       ├── pages/{LoginPage,RegisterPage,DashboardPage,PatientsPage,PatientAssessmentPage,RiskPredictionPage,MedicationSafetyPage,ExplainabilityPage,UnifiedCdssPage,RagAssistantPage,PredictionHistoryPage,ModelInfoPage,ProfileSettingsPage,AdminUsersPage}.jsx
│       └── __tests__/{AuthAndNavigation,ClinicalWorkflows,FrontendVerification,Phase13Pages}.test.jsx
├── docker/postgres/init-schemas.sql
├── scripts/db_backup_restore.py
├── data/
│   ├── raw/synthetic/*.csv (7 synthetic CSVs)
│   ├── reference/{drugbank_ddi_sample,contraindications_sample}.csv
│   └── processed/{patient_splits.csv, split_summary.json, mortality/*, readmission_30d/*}
├── ml_artifacts/ (checkpoints, preprocessing, evaluations, explainability, audits, governance, runtime/prediction_history.jsonl)
├── tests/ (conftest.py, 34 unit/*, 7 integration/*)
└── docs/ (14 technical/phase/readiness docs + COMPLETE_PROJECT_TECHNICAL_DOCUMENTATION.md)
```

*(Individual symbols and cross-module imports for every key module are detailed in Parts 2, 3, 4, 5, 6, 7, 8, 9, and 11 above.)*

---

## PART 15 — DATASET AND REAL-WORLD VALIDATION STATUS

- **Currently Available Local Datasets:** Only `data/raw/synthetic/` (`60` synthetic MIMIC-III-shaped patients -> `56` adults, `66` admissions; `seed=42`), generated `data/processed/`, and illustrative `data/reference/` (`8` `synth_*` ingredients).
- **Real MIMIC-IV Status:** **ZERO genuine MIMIC-IV or MIMIC-IV-Note records exist locally or have been processed.** Per `docs/mimic_iv_access_readiness_checklist.md`, PhysioNet credentialing, CITI training verification, and both `MIMIC-IV` and `MIMIC-IV-Note` Data Use Agreements remain **PENDING**.
- **Models Trained on Synthetic Data:** **100% of local checkpoints** (`Branch A v6.1.0`: LightGBM, Bio_ClinicalBERT fine-tuning, Late-Fusion MLP, Platt calibrators; `Branch B v7.1.0`: GraphSAGE + BPR) were trained solely on synthetic data (`is_synthetic=True`). Pretrained base `emilyalsentzer/Bio_ClinicalBERT` originated on MIMIC-III.
- **Required Workflow After PhysioNet Authorization:**
  1. Complete PhysioNet credentialing & DUAs; place verified native files under `data/raw/mimic_iv/{hosp,icu}/` and optional `data/raw/mimic_iv_note/note/`. Verify SHA-256 hashes.
  2. Run `python -m ml.data_pipeline.run_pipeline --source mimic_iv` writing strictly to **isolated** `data/processed_versions/<run_id>/` using `csv_gz` sharding (`12B.3.0`). Populate `safety.*` from licensed RxNorm/DrugBank sources rather than synthetic CSVs.
  3. **Retrain ALL Branch A models** (`LightGBM`, `Bio_ClinicalBERT` fine-tuning, `Late-Fusion MLP`, `ProbabilityCalibrator`) and **Branch B (`HeteroGraphSAGEBPR`)** into `ml_artifacts/mimic_iv/` (re-run `evaluate_risk.py`, `evaluate_meds.py`, `evaluate_phase8.py`).
  4. Report synthetic development validation and real MIMIC-IV retrospective metrics in strictly **separate tables/sections**, checking subgroup calibration, missing-modality ablations, and `Bio_ClinicalBERT` MIMIC-III/IV pre-training caveats (`leakage_controls.md`).

---

## PART 16 — RESEARCH PAPER ALIGNMENT

- **Paper Title:** *"MediCortex AI: A Multimodal and Explainable Framework for Patient-Centric Clinical Risk Assessment and Medication Decision Support"*.
- **Implemented Contributions & Novel Integrations:**
  - Dual decoupled prediction/recommendation architecture sharing governed `subject_id`/`hadm_id` context without label/metric leakage.
  - Leakage-safe fusion pipeline combining patient-grouped OOF `LightGBM` probabilities with `Bio_ClinicalBERT` pooled embeddings (`z_t`) in `LateFusionMLP` + validation-only Platt calibration.
  - Inductive unseen-patient heterogeneous `GraphSAGE + BPR` constrained strictly by an independent deterministic multi-axis `SafetyScreener` outputting `eligible`/`flagged`/`unresolved`.
  - Invariance-verified, non-overriding separated XAI (`TreeSHAP`, `IntegratedGradients`, `GNNExplainer`).
- **Existing Techniques Reused:** `LightGBM`, Hugging Face `Bio_ClinicalBERT`, Platt/Isotonic calibration, `PyG SAGEConv`, BPR loss, `shap.TreeExplainer`, `Captum LayerIntegratedGradients`, `scikit-learn` TF-IDF + SVD.
- **Missing Experiments / Baselines Needed Before Publication:**
  1. Large-scale real **MIMIC-IV** training & held-out test benchmarks (current synthetic `n=12` mortality / `n=9` readmission cannot support statistical claims).
  2. Comparative literature baselines (e.g., Logistic Regression / XGBoost / ClinicalT5 / early vs attention fusion / GAMENet or SafeDrug comparison on Branch B).
  3. Statistical significance tests (bootstrap 95% CIs, DeLong test for AUROC, ECE/reliability diagrams) and fairness/subgroup evaluations across age/gender/ICU status (currently skipped/flagged `insufficient_sample_size` on `n=9/12`).
  4. Genuine `DrugBank` + `RxNorm` safety knowledge base benchmarking vs `8`-drug synthetic sample fixtures.
- **Claims That MUST Be Avoided:** Never claim clinical efficacy, hospital deployment readiness, mortality reduction, statistical superiority of Late Fusion over LightGBM (`AUROC 0.5185 vs 0.8148` on tiny synthetic `n=12`), or safety guarantee (`"No interaction found in reference database; does not guarantee safety."`).

---

## PART 17 — FINAL PROJECT READINESS ASSESSMENT

| Dimension | Rating | Verified Evidence & Rationale |
|---|---|---|
| **1. Software Engineering Readiness** | **PASS** | Modular layered backend (`core/models/schemas/services/api`), `98` live passing Python unit tests, `15/15` Vitest pass, `oxlint 0 errors`, `vite build` `1.25s`, zero CVE advisories |
| **2. Backend Readiness** | **PASS** | 18 v1 routers (43 OpenAPI paths), lazy DB engine init, typed Pydantic `extra="forbid"`, singleton `ModelRegistry`, exception handlers, rate limiting |
| **3. Frontend Readiness** | **PASS** | 14 clean clinician-facing pages & shared views, RBAC routing, responsive navy/indigo/teal UI, error/loading/empty states, `15/15` Vitest pass |
| **4. Database Readiness** | **PASS (WARN in Sandbox)** | PostgreSQL `18.7`, Alembic `ff11cfafec10 (head)`, 10 ORM tables across `ehr`/`safety`/`public`, FK/CHECK constraints & indexes; live host verified in Phases 12–14 (`sandboxed` terminal cannot open TCP 5432 directly) |
| **5. ML Implementation Readiness** | **PASS** | Real executable LightGBM OOF + Bio_ClinicalBERT (`model.safetensors`) + LateFusionMLP + Platt + Hetero GraphSAGE+BPR pipelines & inference wrappers |
| **6. ML Experimental Validation Readiness** | **WARN** | End-to-end metrics/ablations run cleanly, **but** trained/evaluated only on `n=66/50` synthetic admissions; real MIMIC-IV experiments pending PhysioNet approval |
| **7. Explainability Readiness** | **PASS** | Live `TreeSHAP`, `Captum IG`, soft-mask `GNNExplainer` connected directly to saved checkpoints; `max_diff=0.0`, PHI-safe redaction, `overridden_by_xai=false` |
| **8. Medication Safety Readiness** | **PASS (Synthetic Rules)** | Deterministic `SafetyScreener` (`eligible`/`flagged`/`unresolved`, `8/8` seeded detection) strictly blocks overrides; requires real DrugBank/RxNorm curation for clinical use |
| **9. Security Readiness** | **WARN** | Strong bcrypt, fail-closed HS256 JWT, RBAC, Pydantic validation, log redaction, Compose `:ro`/`no-new-privileges`; lacks TLS, Redis rate-limit, cookie/refresh revocation, DB `audit` schema |
| **10. Research Publication Readiness** | **WARN** | Engineering & leakage governance architecture are paper-grade; manuscript publication requires authorized MIMIC-IV runs, statistical CIs, and literature baselines |
| **11. Professor Review & Local Demo Readiness** | **PASS** | Well-documented, clean clinician UI, verifiable architecture, synthetic disclaimers honored, all unit/UI tests & builds green (`docs/local_demo_guide.md`) |
| **12. Deployment Readiness** | **WARN (Local Cond. GO / Public NO-GO)** | `docker compose config -q` valid, frontend image built (`74.8 MB`), backup/restore tested; backend Docker build locally blocked by WAN throttling; public deploy requires TLS + security ops |

---

## PART 18 — LEARNING AND PRESENTATION GUIDE (FOR B.TECH CSE AI STUDENTS)

### 18.1 Simple Explanation of MediCortex AI
Imagine a smart hospital assistant that helps doctors evaluate two critical questions for an ICU/inpatient case without making dangerous guesses:
1. **"How risky is this patient right now?" (Risk Prediction):** It looks at vital signs, lab results, AND the doctor's typed progress notes together to estimate the probability of in-hospital mortality (within 24 hours) and 30-day hospital readmission.
2. **"Which medications make sense, and are they actually safe?" (Medication Support):** It uses a relationship graph connecting patients, diseases, and drugs to rank candidate medicines—and then runs every candidate through a strict, non-AI rule checker for drug interactions, allergies, kidney/liver limits, and dosing before showing them as **"Medication Candidates (For Clinician Review)"**.
3. **"Why did the AI say that?" (Explainability + Knowledge Assistant):** It highlights which lab values, note words, or disease links influenced the AI—while displaying clear warnings whenever lab values are missing.

### 18.2 Technical Explanation of Every Major Module
- **Data Governance Pipeline (`ml/data_pipeline/`):** Cleans/validates cohort age (`>=18`, caps `>=89`), splits strictly by `subject_id` (70/15/15), cuts off data strictly `< index_time` (24h for mortality, discharge for readmission), standardizes units (`degF->degC`, `umol/L->mg/dL`), builds `93` features fitted only on `train`, and optionally shards `.csv.gz` for low-RAM ingestion.
- **Branch A (`ml/branch_a_risk/`):** `LightGBM` produces 5-fold patient-grouped out-of-fold probabilities `p_GBM`; fine-tuned `Bio_ClinicalBERT` computes 768-dim mean-pooled note embeddings `z_t`; `LateFusionMLP` (`862 -> 128 -> 64 -> 1`) merges `[x_s; p_GBM; z_t]`; `ProbabilityCalibrator` fits Platt scaling on `val` only.
- **Branch B (`ml/branch_b_medication/`):** `HeteroData` graph (`patient`, `diagnosis`, `medication`) processed by a 2-layer bidirectional `SAGEConv` network trained with BPR pairwise ranking loss (`h_u^T h_i > h_u^T h_j`) plus an independent rule-based `SafetyScreener` (`eligible` / `flagged` / `unresolved`).
- **XAI (`ml/explainability/`) & RAG (`ml/rag_knowledge/`):** `TreeSHAP` (LightGBM), `Captum LayerIntegratedGradients` (Bio_ClinicalBERT with `[PAD]` baseline + WordPiece merging), soft-mask `GNNExplainer` (GraphSAGE), plus offline `TfidfVectorizer` + `TruncatedSVD` citation retriever with prompt-injection filters.
- **Full-Stack Web Platform (`backend/`, `frontend/`, PostgreSQL):** FastAPI + SQLAlchemy 2.x + Alembic (`ehr`, `safety`, `public`) + PyJWT/bcrypt RBAC + React/Vite/Tailwind/Recharts clinician workspace.

### 18.3 Why Each Technology & Model Was Selected
- **FastAPI + Pydantic v2:** Automatic OpenAPI Swagger docs, async ASGI speed, strict `extra="forbid"` runtime validation for clinical safety.
- **PostgreSQL + SQLAlchemy 2.x + Alembic:** Schema separation (`ehr` vs `safety`), ACID integrity, `JSONB` rule specs, versioned migrations.
- **React + Tailwind CSS v4 + Recharts:** Responsive enterprise clinician UI with clean visualization of calibrated probabilities, token weights, and SHAP bars.
- **LightGBM + Bio_ClinicalBERT + Late-Fusion MLP:** Tree boosting dominates structured clinical tables; `Bio_ClinicalBERT` understands medical terminology/negations; late fusion with OOF `p_GBM` prevents text/tree overfitting leakage.
- **Inductive GraphSAGE + BPR + Rule-Based Screener:** GraphSAGE inductively handles brand-new unseen patients via message passing; BPR ranks implicit prescriptions; separating ML ranking from deterministic safety rules guarantees high-severity interactions are **never** overridden.

### 18.4 Complete End-to-End Workflow (Step-by-Step Recap)
`Login (JWT)` -> `Dashboard (Health + Model Readiness)` -> `Clinical Assessment Form (Strict < index_time Validation)` -> `Branch A (93 Structured + Clinical Note -> Calibrated Mortality & Readmission Probabilities)` + `Branch B (Inductive Subgraph -> BPR Ranking -> Deterministic SafetyScreener)` + `Separate Post-Hoc XAI (SHAP, IG, GNNExplainer)` -> `PHI-Free Prediction History Log` -> `Clinician Review UI`.

### 18.5 Key Terminology Glossary
- **Temporal Data Leakage:** Accidentally using future data (post-landmark labs, discharge summaries, final billing ICD codes) to train or evaluate an earlier prediction.
- **Patient-Level Splitting:** Grouping all admissions of the same `subject_id` into one split (`train`, `val`, or `test`) so models cannot memorize patient identity.
- **Out-of-Fold (OOF) Predictions:** Generating predictions on training samples using models trained only on *other* patient folds so downstream fusion avoids overfitting.
- **Probability Calibration (Platt Scaling):** Mapping raw model scores to realistic probabilities using a validation set so `"30%"` meaningfully reflects observed frequency.
- **Inductive Graph Learning:** Generating embeddings for brand-new unseen nodes (new patients) from their neighbors/features without retraining the graph model.
- **Bayesian Personalized Ranking (BPR):** Pairwise ranking loss pushing observed patient-medication pairs above unobserved ones.
- **Deterministic Safety Screening:** Exact rule matching (never probabilistic/ML) ensuring severe DDIs, allergies, or renal thresholds always flag unsafe candidates.
- **Unresolved vs Eligible Candidate:** `unresolved` means required safety inputs (e.g., creatinine, allergy list) were missing—never assumed safe.
- **Prediction Invariance:** Proof that running an XAI explainer produces `0.0` change in model output (`overridden_by_xai = false`).

### 18.6 30 Likely Professor Viva Questions & Concise Answers
1. **What is the core objective of MediCortex AI?** Build a leakage-safe multimodal CDSS combining risk prediction, inductive medication ranking with deterministic safety screening, and separated explainability.
2. **Why is your data currently synthetic, and do you claim clinical accuracy?** PhysioNet MIMIC-IV credentialing is pending; all checkpoints use synthetic development data (`is_synthetic=True`), and zero clinical performance is claimed.
3. **Why did you separate PostgreSQL into `ehr`, `safety`, and `public` schemas?** To isolate patient clinical records (`ehr`), curated pharmacological safety rules (`safety`), and authentication/RBAC accounts (`public`).
4. **How do you prevent patient leakage across train/val/test splits?** `splitter.py` groups strictly by `subject_id` (70/15/15, `seed=42`) verified with `0` patient or admission overlap.
5. **What is the difference between Mortality and 30-Day Readmission index times?** Mortality uses `admittime + 24h` (blocking billing codes & discharge notes); readmission uses `dischtime` and excludes in-hospital deaths (`competing_death_flag`).
6. **Why do you fit `SimpleImputer` and `StandardScaler` on `train` only?** Fitting statistics on `val`/`test` leaks future distribution medians and variances into training features.
7. **How does the system handle missing lab values?** Tracks 11 explicit binary missingness indicators (`is_missing_flag`), imputes medians for Branch A inference, and marks Branch B safety checks `unresolved` if required safety labs are absent.
8. **Why does Branch A use 93 structured features?** `11` canonical measurements × `5` aggregations (`last, mean, min, max, count`) + `11` missingness flags + demographics, ICU indicators, and comorbidity flags.
9. **What is `feature_schema_hash` and why enforce it?** A SHA-256 digest of the exact ordered 93 feature names verified at runtime by `ModelRegistry` to prevent silent feature-order mismatch bugs.
10. **Why use `emilyalsentzer/Bio_ClinicalBERT` instead of generic BERT?** It is pretrained on biomedical abstracts and MIMIC-III clinical notes, capturing clinical abbreviations and medical phrasing better.
11. **How do you handle notes longer than 512 tokens?** Overlapping sliding-window chunking (`max_length=512`, `stride=64`) followed by uniform mean pooling across chunks per admission.
12. **Why use patient-grouped OOF LightGBM probabilities inside Late-Fusion MLP?** If in-sample LightGBM training predictions were fed to the MLP, the MLP would over-trust `p_GBM` and fail to generalize on unseen patients.
13. **Why fit Platt scaling only on `val` instead of `train` or `test`?** Fitting on `train` overfits calibration curves; fitting on `test` causes evaluation leakage.
14. **Why are Branch A and Branch B decoupled?** Risk endpoints and medication co-prescription signals serve distinct clinical tasks; decoupling prevents prognosis labels from leaking into therapy ranking.
15. **How does GraphSAGE handle a brand-new unseen patient during live inference?** `build_inductive_patient_subgraph()` builds a transient subgraph from pre-index vitals, diagnoses, and historical meds and aggregates learned neighborhood weights without retraining.
16. **What is BPR loss in Branch B?** `-mean(log(sigmoid(pos_score - neg_score)))`, encouraging observed historical medications to score above sampled unobserved ones.
17. **Can GraphSAGE override a drug-drug interaction rule if the BPR score is high?** Never. `SafetyScreener` runs independently after ranking and forcibly excludes `major`/`contraindicated` candidates (`flagged_excluded_severe`).
18. **What happens if a candidate has no matching rule in `ddi_rules`?** It is marked `eligible` with `ddi_status="not_found"` AND always carries the warning *"No interaction found in reference database; does not guarantee safety."*
19. **Why keep TreeSHAP, Integrated Gradients, and GNNExplainer outputs separate?** Tree, transformer, and graph attributions live on incomparable mathematical scales and explain distinct clinical tasks.
20. **How do you protect patient privacy in Integrated Gradients and logs?** `SensitiveDataRedactionFilter` scrubs raw note keys/Bearer tokens/DB URIs, `prediction_history.jsonl` stores zero PHI/notes, and IG masks identifiers while returning only aggregated tokens.
21. **How does your offline RAG Knowledge Assistant avoid hallucinations?** Uses deterministic `TfidfVectorizer` + `TruncatedSVD` exclusively over allowlisted local docs, enforces a similarity floor (`insufficient_evidence=true`), and detects prompt injections.
22. **Why choose `psycopg 3` with SQLAlchemy `URL.create()`?** Avoids special-character URL encoding failures (like `@` in DB passwords) and supports modern SQLAlchemy 2.x typing.
23. **How is RBAC enforced cleanly?** FastAPI `Depends(require_roles(...))` dependencies verify active status and role on every route (`admin`, `clinician`, `researcher`); public registration defaults strictly to `researcher`.
24. **Why lazy-initialize the database engine in `database.py`?** Allows importing ORM models in CI unit tests and schema tools without requiring live production PostgreSQL credentials at module import time.
25. **How does `ingestion.py` handle 30+ GB MIMIC-IV files on a 16–32 GB laptop?** Streams CSV/CSV.GZ in chunks (`250,000` rows), projects only required columns (`usecols`), normalizes units incrementally, and supports `csv_gz` sharding (`12B.3.0`).
26. **What is unit quarantine in Phase 12B.2?** Instead of guessing whether an unknown unit or missing `valueuom` matches canonical units, `standardize_and_flag_measurements()` quarantines the row with an explicit audit reason.
27. **How is the UI protected from showing fake or unvalidated clinical advice?** `DisclaimerBanner` and `MedicationCandidatesView` consistently label synthetic models, display missing-data warnings, and disable autonomous prescribing.
28. **How are Recharts visualizations driven in the frontend?** Strictly from real API JSON payloads (`calibrated_probability`, `shap_value`, token attribution, edge importance) or empty states—no hardcoded chart data.
29. **What tools automate QA & CI?** `pytest` (`98` unit + `19` integration functions), `vitest` (`15` tests), `oxlint`, `vite build`, `pip-audit`, `npm audit`, `docker compose config -q`, and `.github/workflows/ci.yml`.
30. **What are the top next steps after PhysioNet MIMIC-IV approval?** Place verified CSV.GZ tables under `data/raw/mimic_iv/`, run `--source mimic_iv` preprocessing into `data/processed_versions/`, load licensed DrugBank/RxNorm rules, retrain Branch A & B, and evaluate on held-out test patients.

### 18.7 15 Challenging Research-Defense Questions & Honest Answers
1. **Why is Late-Fusion AUROC (0.5185) lower than LightGBM alone (0.8148) on synthetic Mortality test data?** On `n=12` test (`9` train-to-val calibration, `45` train rows), an `862`-dim MLP easily overfits `768`-dim synthetic text vectors compared to low-depth LightGBM (`max_depth=4`). We report this gap transparently (`mortality_metrics.json`) and defer fusion conclusions until full MIMIC-IV training (`10^4–10^5` admissions).
2. **Does `Bio_ClinicalBERT` introduce indirect MIMIC-III temporal/cohort overlap when evaluated on MIMIC-IV?** Yes—`Bio_ClinicalBERT` was pre-trained on MIMIC-III notes (`2001–2012`), which overlaps portions of MIMIC-IV (`2008–2019`). We explicitly document this overlap limitation in `docs/leakage_controls.md` and plan temporal split sensitivity checks (e.g., `2017–2019` cohort) post-access.
3. **Why treat unobserved prescriptions as negatives in BPR?** Standard BPR assumption (`implicit feedback`): unobserved drugs aren't proven contraindicated, only unrecorded in the encounter (`medication_ranking_metrics.json` disclaimer); deterministic `SafetyScreener` enforces true contraindications afterward.
4. **Why is Platt calibration returning `experimental_small_sample` and zero test F1 at 0.5 threshold?** Synthetic `val` has only `2` mortality positives (`n=9`) and `1` readmission positive (`n=7`), compressing calibrated probabilities below `0.5`. Larger validation splits + threshold optimization (`Youden` / PR curve on `val`) will calibrate thresholds properly on MIMIC-IV.
5. **Can `SafetyScreener` miss an interaction if `active_ingredient_ids` or allergy lists are incomplete?** Yes—which is why missing clinical state yields `unresolved` (not `eligible`) and `not_found` explicitly states it does not guarantee clinical safety.
6. **Why build custom soft-mask `GNNExplainer` instead of off-the-shelf PyG `Explainer`?** Custom `_weighted_sage_forward` cleanly integrates edge masks across `HeteroData` bipartite `SAGEConv` layers while proving zero perturbation of held-out `SafetyScreener` outcomes and target edge masking.
7. **Is `ICD-9` sufficient for MIMIC-IV which mixes `ICD-9-CM` and `ICD-10-CM`?** `ml/config/preprocessing_config.yaml` already supports dual prefixes (e.g., `["428", "I50"]`, `["401", "I10"]`, `["585", "N18"]`), though native MIMIC-IV `icd_version` normalization needs expansion across all clinical/safety rule mappings on real data.
8. **What happens if MIMIC-IV `INR (51237)` has `NULL` `valueuom` in `hosp/labevents`?** Currently `missing_unit` quarantines null units cleanly; `docs/mimic_iv_governance_and_scale_spec.md` explicitly flags `INR` unit policy as an open check once `d_labitems` + real `labevents` are inspected post-DUA.
9. **Why use `csv_gz` sharding instead of Apache Parquet?** Local dependency freeze (`baseline_inventory.json`) excluded adding `PyArrow` without approval; `ShardedCsvGzWriter` delivers bounded memory streaming with SHA-256 verification cleanly on pure stdlib/Pandas/gzip.
10. **Why doesn't the RAG assistant use a generative LLM (e.g., GPT/Llama)?** To eliminate generative hallucination and external PHI transmission in a clinical-governance assistant; offline `TF-IDF + TruncatedSVD` returns strictly extractive, hash-verified citations.
11. **Does an in-memory `SlidingWindowRateLimiter` scale horizontally across Gunicorn/Uvicorn workers?** No—each worker holds separate memory; documented as a gap requiring Redis if deployed multi-worker.
12. **Why keep historical `prediction_history.jsonl` outside PostgreSQL?** Avoids unapproved migrations during Phase 13 and enforces zero relational link to `ehr.patients`, ensuring strict anonymity (`user_id`/`role` + de-identified outputs only).
13. **How do you guarantee XAI doesn't subtly change dropout/eval behavior during inference?** Every explainer sets `model.eval()` and logs automated invariance tests (`max_diff = 0.0`, `reproducibility_cosine_similarity = 1.0`).
14. **Why did subgroup evaluation show `insufficient_sample_size` in Branch A reports?** Synthetic test sets (`n=12`/`n=9`) yield subgroup slices with `<10` samples or single class, so `evaluate_risk.py` refuses misleading stratified AUROCs rather than reporting noisy numbers.
15. **How would you benchmark Branch B competitively for publication?** Add frequency/popularity baseline, logistic diagnosis-to-drug baseline, and graph baselines (`GAMENet` / `SafeDrug` style memory/DDI regularization) on full MIMIC-IV encounters with paired bootstrap CIs.

### 18.8 5-Minute Project Presentation Script
> **"Good morning/afternoon Professors. My project is *MediCortex AI: A Multimodal and Explainable Framework for Patient-Centric Clinical Risk Assessment and Medication Decision Support*.**
> **Problem:** Hospital risk models often suffer from temporal data leakage—accidentally using billing diagnoses or discharge summaries for early predictions—while medication recommenders can rank unsafe drug combinations if clinical interactions aren't deterministically checked.**
> **Architecture:** MediCortex AI solves this through five decoupled layers built on FastAPI, PostgreSQL 18, PyTorch, and React. First, our data pipeline enforces strict pre-index temporal cutoffs (`< admittime + 24h` for 24-hour mortality and `< dischtime` for 30-day readmission) and patient-level 70/15/15 splits with zero patient overlap.**
> **Branch A** predicts calibrated mortality and readmission risks by fusing 5-fold patient-grouped LightGBM out-of-fold probabilities with fine-tuned `Bio_ClinicalBERT` note embeddings in a Late-Fusion MLP, calibrated strictly on validation data.**
> **Branch B** builds an inductive heterogeneous Patient–Diagnosis–Medication graph using GraphSAGE and Bayesian Personalized Ranking so brand-new patients can be scored without retraining. Crucially, every ranked medication then passes through an independent deterministic `SafetyScreener` checking PostgreSQL/reference DDI, allergy, renal/organ, dosage, and route rules—separating results into **Eligible**, **Flagged**, and **Unresolved** `"Medication Candidates (For Clinician Review)"`. ML scores can never override safety rules.**
> **Explainability & Interface:** TreeSHAP, Captum Integrated Gradients (with PHI redaction), and HeteroGNNExplainer remain separated and invariance-verified (`max_diff = 0.0`), alongside an offline citation-grounded Knowledge Assistant. Our React workspace presents this clearly for clinicians while centralizing technical provenance. Currently, all trained checkpoints use synthetic development data (`98` unit tests and `15` frontend tests passing), as PhysioNet MIMIC-IV credentialing is pending. Once approved, our chunked `.csv.gz` pipeline is ready for large-scale retraining and clinical validation. Thank you!"**

### 18.9 15-Minute Detailed Technical Presentation Structure
1. **Slide 1–2 (2 min) — Clinical Motivation & Leakage Failures:** Why naive EHR ML fails (patient overlap, billing/discharge leakage, black-box unsafe med suggestions).
2. **Slide 3–4 (3 min) — System & Database Architecture:** 5-layer decoupled architecture, PostgreSQL 18 schemas (`ehr`, `safety`, `public`), JWT + 3-role RBAC, FastAPI + React + Nginx deployment design.
3. **Slide 5–6 (3 min) — Governed Data Pipeline & MIMIC-IV Readiness:** `temporal_gatekeeper.py`, `clinical_mappings.yaml` (11 canonical vitals/labs + unit quarantine), `93`-feature schema SHA-256, `250k`-row chunked ingestion + `12B.3.0` `csv_gz` sharding.
4. **Slide 7–8 (3 min) — Dual ML Branches & Deterministic Safety:** Branch A (`LightGBM OOF` + `Bio_ClinicalBERT` + `LateFusionMLP` + Platt) vs. Branch B (`Inductive Hetero GraphSAGE + BPR` + `SafetyScreener` `eligible/flagged/unresolved` separation).
5. **Slide 9–10 (2 min) — Separated XAI & Offline Grounded RAG:** `TreeSHAP`, `Captum IG` (wordpiece + PHI redaction), `GNNExplainer` (`overridden_by_xai=false`), and prompt-injection-resistant `TF-IDF + SVD` assistant.
6. **Slide 11–12 (2 min) — Live Verification, Honest Limitations & Roadmap:** `98` Python unit tests + `15/15` Vitest + `oxlint` 0 errors, synthetic-only disclaimer (`n=66/50`), WAN Docker build note, and PhysioNet MIMIC-IV retraining plan.
