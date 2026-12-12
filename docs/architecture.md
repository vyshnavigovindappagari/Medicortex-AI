# MediCortex AI — System Architecture

> **Reference:** *"MediCortex AI: A Multimodal and Explainable Framework for Patient-Centric Clinical Risk Assessment and Medication Decision Support"*

## Five-Layer Decoupled Architecture

1. **Layer 1 — Data Governance & Temporal Gatekeeper**
   - Validates `subject_id`, `hadm_id`, timestamps, measurement units, and code-system versions.
   - Enforces the **strict temporal rule**: only information available prior to the task index time may enter preprocessing or inference.
   - Logs all transformations for auditability.

2. **Layer 2 — Modality-Specific Preprocessing & Patient Integration**
   - **Structured EHR:** Unit standardization, out-of-range detection, clinically relevant missingness indicators, and train-only imputation.
   - **Clinical Notes:** Conservative cleaning preserving negation and temporal expressions; chunked/truncated to fit `Bio_ClinicalBERT` token limits.
   - **Medications & Diagnoses:** Drug normalization to active ingredients mapped to DrugBank/DDI identifiers; pre-index diagnostic context only.

3. **Layer 3 — Two Parallel Model Branches (Decoupled)**
   - **Branch A (Multimodal Risk Prediction):**
     - `LightGBM` produces structured risk score `p_GBM` (out-of-fold during training).
     - `Bio_ClinicalBERT` produces uniformly pooled note embedding `z_t` (with missing-note handling).
     - `Late-Fusion MLP` concatenates `z_f = [x_s; p_GBM; z_t]` into separate heads for **In-Hospital Mortality (24h landmark)** and **30-Day Readmission (discharge index)**, calibrated on validation data.
   - **Branch B (Medication Candidate Ranking):**
     - Heterogeneous Patient–Diagnosis–Medication graph (`patient->diagnosis`, `patient->medication`, `diagnosis->medication`).
     - Inductive `GraphSAGE` encoder + `Bayesian Personalized Ranking (BPR)` pairwise objective.
   - **Decoupling Rule:** Branches share governed patient and encounter IDs only—never labels, index times, or evaluation metrics.

4. **Layer 4 — Safety Screening & Explainability Controls**
   - **Deterministic Safety Screening:** Separate post-processing filter (not a BPR training objective) checking DDIs, allergies, patient-specific contraindications, dosage, route, indication, organ function, and missing-data status (`not_found`, `flagged` with severity, `unresolved`).
   - **Explainability (Module 3):** `TreeSHAP` (LightGBM), `Integrated Gradients` (Bio_ClinicalBERT + fusion), and `GNNExplainer` (GraphSAGE)—kept separate, non-combinable, and non-causal.

5. **Layer 5 — Clinician-Facing Dashboard**
   - Presents calibrated risk estimates, screened medication candidates, and separate explanations.
   - **Final clinical decision always stays with the clinician.**

## Implemented Backend Persistence & API Foundation (Phases 2–3)

- **Configuration & Database (`backend/app/core/config.py`, `backend/app/core/database.py`):** Loads settings from the root `.env` file via `pydantic-settings`, safely builds `postgresql+psycopg` URLs with `sqlalchemy.engine.URL.create()`, and preserves `ehr` and `safety` schema separation on SQLAlchemy 2.x `Base.metadata`.
- **FastAPI Entry Point (`backend/app/main.py`, `backend/app/api/v1/`):** Exposes `GET /`, `GET /api/v1/health` (verifying PostgreSQL connectivity and `ehr`/`safety` schema presence), and Swagger UI at `/docs`.
- **Relational Schemas & Migrations (`backend/app/models/`, `backend/alembic/`):** Multi-schema ORM models (`ehr`: 6 tables; `safety`: 3 tables; `public.users`: 1 auth/RBAC table) managed with Alembic (`include_schemas=True`, version tracking in `public.alembic_version`).

## Authentication, RBAC & Clinical APIs (Phase 4)

- **Authentication (`backend/app/core/security.py`, `backend/app/api/v1/auth.py`):** Bcrypt password hashing (`passlib`) and signed `PyJWT` Bearer access tokens (`sub`, `role`, `type="access"`, `iat`, `exp`). Requires `JWT_SECRET_KEY` in `.env` with no hardcoded fallback.
- **Role-Based Access Control (`backend/app/api/deps.py`, `backend/app/api/v1/users.py`):**
  - **Admin (`admin`):** Full user/RBAC management (`/api/v1/users`), safety reference curation (`/api/v1/safety`), and clinical EHR CRUD.
  - **Clinician (`clinician`):** Clinical EHR read/write (`/api/v1/patients`, `/admissions`, `/clinical-measurements`, `/clinical-notes`, `/diagnoses`, `/medications`) and safety reference read access.
  - **Researcher (`researcher`, default for public `/api/v1/auth/register`):** Read-only access to EHR and safety reference endpoints; blocked from mutating clinical records, safety rules, or users.
  - **Inactive accounts (`is_active=false`):** Blocked at login and across all protected endpoints (`403 Forbidden`).
- **Service & Schema Separation (`backend/app/schemas/`, `backend/app/services/`):** Pydantic v2 request/response schemas (never exposing `hashed_password`) and decoupled service modules enforcing adult admission checks (`age >= 18`), parent entity validation, temporal ordering, and pre-index/discharge-summary leakage filters.

## Clinical Data Ingestion, Governance & Leakage Controls (Phase 5B)

- **Multi-Source Ingestion (`ml/data_pipeline/ingestion.py`):** Supports native **MIMIC-IV** (`hosp`, `icu`, optional dictionary tables `d_items`, `d_labitems`, `d_icd_diagnoses`, and optional **MIMIC-IV-Note** `discharge`/`radiology`) alongside Phase 5A synthetic testing fixtures (`DATA_SOURCE=synthetic`). Normalizes all timestamps to UTC, preserves `subject_id -> hadm_id -> stay_id`, and supports hospital admissions without ICU stays or chartevents.
- **Cohort & Quality Validation (`ml/data_pipeline/validation.py`):** Enforces required columns, FK integrity, duplicate detection, missingness reporting, MIMIC-IV `anchor_age` + age-89+ adult cohort policy (`age >= 18` without reconstructing exact shifted ages), and competing-risk identification (`competing_death_flag` for in-hospital deaths).
- **Patient-Level Splitting (`ml/data_pipeline/splitter.py`):** Deterministic 70/15/15 split strictly by `subject_id` (`random_seed=42`) with zero overlap verification, persisted to `data/processed/patient_splits.csv` and `data/processed/split_summary.json`.
- **Temporal Gatekeeper & Audit Logging (`ml/data_pipeline/temporal_gatekeeper.py`):** Separate `gatekeep_mortality` (`admittime + 24h`) and `gatekeep_readmission` (`dischtime`) functions using strict `<` cutoffs, rejecting missing timestamps, excluding discharge summaries and billing codes, separating `features_admissions` from outcome `labels`, and writing `ml_artifacts/governance/governance_audit.json` without storing patient names or note text.
- **PhysioNet DUA Requirement:** Real MIMIC-IV and MIMIC-IV-Note access requires PhysioNet credentialing and compliance with the dataset Data Use Agreement.

## Modality-Specific Preprocessing & Feature Store (Phase 5C — Implemented)

- **Structured Clinical Preprocessing (`ml/data_pipeline/structured_preprocessor.py`):** Configurable unit conversion (`degF -> degC`, `umol/L -> mg/dL`, `mmol/L -> mg/dL`) flagging unknown units without guessing, physiological plausibility flags (`is_out_of_range`) preserving original values, explicit missingness indicators (`heart_rate_missing`, `temperature_missing`, `creatinine_missing`, `sodium_missing`, `clinical_note_missing`, etc.), pre-index comorbidity & medication history features, and **train-only** `SimpleImputer(strategy="median")` + `StandardScaler` saved under `ml_artifacts/preprocessing/`.
- **Clinical Notes Preprocessing (`ml/data_pipeline/text_preprocessor.py`):** Conservative cleaning preserving negation (`no`, `denies`, `without`), temporality, numbers, and abbreviations; deduplication; missing-note handling; and 512-token chunking with overlapping stride (`emilyalsentzer/Bio_ClinicalBERT` when locally cached, or offline deterministic fallback without downloading weights).
- **Medication Normalization (`ml/data_pipeline/medication_normalizer.py`):** Conservative drug-name normalization mapped against `data/reference/` synthetic fixtures with explicit `mapped`, `unmapped`, and `ambiguous` statuses.
- **Transformation Audit Logs & CLI (`ml/data_pipeline/transformation_logger.py`, `preprocess.py`):** Structured JSONL logs under `ml_artifacts/transformation_logs/` (without raw note text or patient names) and reproducible split outputs under `data/processed/<task>/` via `python -m ml.data_pipeline.preprocess --split all`. (Model training for LightGBM, Bio_ClinicalBERT, MLP, GraphSAGE, and XAI remains planned for Phase 6+.)

## End-to-End Pipeline Orchestration & Artifact Verification (Phase 5D — Implemented)

- **Orchestrator (`ml/data_pipeline/run_pipeline.py`):** Executes 6 fail-fast stages in order: (1) `config_validation`, (2) `dataset_preparation`, (3) `modality_preprocessing` (Phase 5B+5C), (4) `governance_validation`, (5) `artifact_validation`, and (6) atomic report generation under `ml_artifacts/pipeline_runs/<run_id>/`.
- **Source Isolation & Error Handling:** Explicitly supports `--source synthetic` and `--source mimic_iv` with provenance verification (never mixing sources or silently falling back from `mimic_iv` to `synthetic`), supports `--validate-only` (verifies artifacts without modifying them), stops dependent stages on any failure, and validates row counts, split column consistency, zero NaN/Inf in features, zero patient overlap, SHA-256 checksums, and JSONL transformation logs.
- **Tokenizer Note:** Unless `emilyalsentzer/Bio_ClinicalBERT` is cached locally, Phase 5C/5D runs record `tokenizer_backend="deterministic_offline_fallback"` as a non-clinical testing fallback rather than the genuine `Bio_ClinicalBERT` tokenizer.

## Branch A: Multimodal Clinical Risk Prediction & Calibration (Phase 6 — Implemented)

- **Separate Endpoint Pipelines (`ml/branch_a_risk/`):** Independent pipelines for `mortality` (24h post-admission landmark) and `readmission_30d` (discharge index, competing in-hospital deaths excluded), sharing no heads, labels, or calibration objects.
- **Validated Dataset Loader (`ml/branch_a_risk/data_loader.py`):** Loads aligned Phase 5C structured features (`x_s`, 93 columns) and binary labels, blocks identifier/outcome leakage via `FORBIDDEN_FEATURE_COLUMNS`, checks SHA-256 feature schema consistency, verifies zero NaN/Inf, and recovers temporally gated cleaned clinical notes aligned by `hadm_id`.
- **Structured Baseline & Patient-Grouped OOF (`ml/branch_a_risk/lightgbm_model.py`):** Regularized binary `LGBMClassifier` with class-imbalance weighting (`scale_pos_weight`) and 5-fold patient-grouped (`subject_id`) Out-of-Fold probabilities (`p_GBM`) for training samples so fusion never sees in-sample LightGBM fits.
- **Bio_ClinicalBERT Note Encoder (`ml/branch_a_risk/clinical_bert_model.py`):** Fine-tunes `emilyalsentzer/Bio_ClinicalBERT` with `AdamW` + `BCEWithLogitsLoss`, handles `<=512`-token overlapping chunks, applies uniform mean pooling over non-padding tokens and deterministic admission averaging (`z_t` in `R^768`), and outputs exact zero embeddings for admissions with missing eligible notes. Fails explicitly with `PretrainedModelUnavailableError` if genuine weights cannot be loaded (never silently substituting fake/random weights for genuine training).
- **Late-Fusion MLP (`ml/branch_a_risk/late_fusion_mlp.py`):** PyTorch MLP (`128 -> 64 -> 1` with `Dropout(0.25)`) trained over `z_f = [x_s; p_GBM; z_t]` (862 dimensions) using `BCEWithLogitsLoss` and `Adam`, keeping the official validation split reserved for calibration.
- **Validation-Only Calibration (`ml/branch_a_risk/calibration.py`):** Supports `platt` (logistic on logits) and `isotonic` regression fitted strictly on validation predictions, recording `experimental_small_sample` or `unavailable_single_class` safeguards when validation cohorts are small.
- **Evaluation, Inference & Runner (`ml/evaluation/evaluate_risk.py`, `ml/branch_a_risk/inference.py`, `ml/branch_a_risk/run_branch_a.py`):** Generates AUROC, AUPRC, Sensitivity, Specificity, Precision, Recall, F1, MCC, Brier score, confusion matrices, modality ablations, missing-modality checks, subgroup checks (`insufficient_sample_size` when `<10` or single-class), deterministic inference, and versioned JSON/Markdown run reports under `ml_artifacts/branch_a/` and `ml_artifacts/evaluations/branch_a/`.

## Branch B: Medication Candidate Ranking & Deterministic Safety Screening (Phase 7 — Implemented)

- **Heterogeneous Knowledge Graph (`ml/branch_b_medication/graph_builder.py`):** Builds PyTorch Geometric `HeteroData` graphs with 3 node types (`patient`, `diagnosis`, `medication` canonical normalized ingredients only) and 3 directed edge types: `(patient, has_diagnosis, diagnosis)`, `(patient, received_medication, medication)`, and `(diagnosis, associated_with, medication)`. Enforces strict pre-index temporal rules, excludes billing codes and patient identifiers from learned features, builds vocabularies and diagnosis-medication edges strictly on `train`, and masks target medication edges out of message passing.
- **Inductive GraphSAGE + BPR (`ml/branch_b_medication/graphsage_bpr.py`):** Multi-layer PyG `SAGEConv(..., aggr="mean")` encoder with edge-type-specific weights and inductive reverse aggregation so unseen patients receive `s_ui = h_u^T h_i` scores via `build_inductive_patient_subgraph` without retraining. Trained with Bayesian Personalized Ranking (BPR) pairwise loss, negative sampling excluding observed and target medications, `Adam` + L2 regularization, and validation loss checkpointing (`ml_artifacts/branch_b/graphsage_bpr.pt`).
- **Deterministic Safety Screener (`ml/branch_b_medication/safety_screener.py`):** Separate rule engine reading `safety.drug_ingredients`, `safety.ddi_rules`, and `safety.contraindication_rules` via SQLAlchemy ORM (`SafetyScreener.from_db_session`) or illustrative synthetic reference CSV fixtures (`from_synthetic_reference_csvs`). Performs order-invariant pairwise DDI lookup and patient contraindication checks (`allergy`, `organ_function`, `dosage`, `route`, `indication`), returning explicit `flagged`, `unresolved`, or `not_found` statuses (`"No interaction found in reference database; does not guarantee safety."`).
- **Pipeline & Evaluation (`ml/branch_b_medication/pipeline.py`, `ml/evaluation/evaluate_meds.py`):** Separates outputs into `eligible_candidates`, `flagged_candidates`, and `unresolved_candidates` under the label `"Medication Candidates (For Clinician Review)"`, and evaluates `Precision@5`, `Recall@5`, `NDCG@5`, `MRR`, `Jaccard@5`, `F1@5`, `ddi_rate_vs_active`, `ddi_rate_intra_topk_pairs`, and seeded synthetic safety rule detection under `ml_artifacts/evaluations/branch_b/`.

## Explainable AI (XAI) Layer (Phase 8 — Implemented)

- **LightGBM SHAP (`ml/explainability/shap_explainer.py`):** Uses `shap.TreeExplainer` without modifying models to compute global feature importance strictly on `train` and local patient explanations on `test`, verifying local additivity and exact prediction invariance (`max_diff = 0.0`).
- **ClinicalBERT Integrated Gradients (`ml/explainability/integrated_gradients.py`):** Uses Captum `LayerIntegratedGradients` on the saved fine-tuned `emilyalsentzer/Bio_ClinicalBERT` word-embedding layer with a `[PAD]` baseline (preserving `[CLS]`/`[SEP]`), aggregates WordPiece subwords into readable terms, redacts numeric/patient identifiers, handles missing notes cleanly, and logs convergence delta.
- **GraphSAGE + BPR GNNExplainer (`ml/explainability/gnn_explainer.py`):** Optimizes continuous node-feature and relation-edge masks over `(patient, has_diagnosis, diagnosis)`, `(patient, received_medication, medication)`, and `(diagnosis, associated_with, medication)` with frozen model parameters, verifies edge-deletion faithfulness and prediction invariance, and preserves deterministic safety decisions (`overridden_by_xai = false`).
- **Unified Patient Reports & Evaluation (`ml/explainability/unified_report.py`, `ml/evaluation/evaluate_phase8.py`):** Generates per-patient JSON reports under `ml_artifacts/explainability/patient_reports/` separating Branch A risk explanations from Branch B medication explanations (`model_evidence`, `safety_rules`, `missing_information`), plus full stability/invariance/leakage evaluation under `ml_artifacts/evaluations/phase_8/`.

## Phase 9 FastAPI Clinical Decision Support Integration (Implemented)

- **Centralized Model Registry (`backend/app/services/model_registry.py`):** Thread-safe lazy singleton caching Branch A models (`LightGBM`, `Bio_ClinicalBERT`, `LateFusionMLP`, `ProbabilityCalibrator`), Phase 5C train-fitted `imputer.joblib`/`scaler.joblib`, Branch B `HeteroGraphSAGEBPR`, and `shap.TreeExplainer` explainers without retraining or modifying checkpoints.
- **Clinical ML & CDSS Service (`backend/app/services/clinical_ml_service.py`):** Transforms `PatientClinicalInput` exclusively through saved Phase 5C preprocessors, runs Branch A risk predictions, unseen-patient Branch B ranking, deterministic `SafetyScreener` screening (`postgresql_safety_orm` when PostgreSQL `safety.*` rules are present, or illustrative `synthetic_reference_csv` fallback when DB safety tables are empty), real-time SHAP/IG/GNNExplainer attribution, and unified CDSS aggregation.
- **Security, Rate Limiting & API Routers (`backend/app/core/rate_limit.py`, `backend/app/api/v1/`):** Exposes OpenAPI-documented routes `/clinical-inputs/validate`, `/risk/{predict,mortality,readmission}`, `/cdss/medications/recommend`, `/cdss/safety/screen`, `/xai/{shap,integrated-gradients,gnn-explainer,unified}`, and `/decision-support/{assess,models/status}` behind JWT authentication (`require_authenticated`), inactive-user rejection, Pydantic schema validation, temporal leakage guards, raw clinical note non-exposure, and sliding-window HTTP `429` rate limiting. (Frontend UI completed in Phase 10.)

## Phase 12B Part 1: Chunked MIMIC-IV Ingestion Architecture (Implemented)

- **Streaming CSV / CSV.GZ Reader (`ml/data_pipeline/ingestion.py`):** `_stream_table_chunks` streams every table using `with pd.read_csv(..., usecols=..., chunksize=...) as reader:` for guaranteed resource cleanup, normalizing column headers across chunks, projecting only required/canonical columns before DataFrame allocation, and concatenating retained chunks once at stream completion.
- **Configuration & Scale Defaults (`ml/config/pipeline_config.yaml` & `ml/data_pipeline/run_pipeline.py`):** `IngestionConfig` defaults to `chunk_size=250_000` rows (`chartevents_chunk_size=250_000`, `labevents_chunk_size=250_000`), overridable via `--chunk-size`, with optional `filter_to_cohort_hadm_ids`, `filter_to_configured_itemids` (`allowed_itemids`), and cross-chunk `deduplicate_events`, logging `chunking_summary` metadata into `governance_audit.json`.

## Phase 12B Part 3: Memory-Bounded Partitioned Feature Store Architecture (`12B.3.0`, Implemented)

- **Streaming Audit Logger (`ml/data_pipeline/transformation_logger.py`):** Supports optional file-backed JSONL streaming (`stream_path`, `flush_every`, `buffer_in_memory=False`, `flush()`, `close()`, context-manager cleanup, 256-character PHI long-text redaction) without retaining full audit histories in RAM.
- **Source-Level Event Streaming & Vectorized Batching (`ml/data_pipeline/ingestion.py`, `structured_preprocessor.py`, `text_preprocessor.py`, `medication_normalizer.py`, `preprocess.py`):** `ingest_clinical_data(..., stream_heavy_events=True)` + `iter_event_table_chunks(...)` stream `chartevents`, `labevents`, and `clinical_notes` per endpoint sequentially (`mortality` completes and frees memory before `readmission_30d`), using group-vectorized unit normalization, `MeasurementFeatureAccumulator` incremental statistics, bounded `admission_batch_size` (`5000`) extraction, and aligned note chunk flushing. Preserves the exact 93-feature schema (`schema_hash = 99c5792d113b31d5a69ad81edcecf0af42bfe03c96c1f6be4b6ca0761ef69320`).
- **Atomic `csv_gz` Sharding & Versioning (`ml/data_pipeline/partitioning.py`):** `ShardedCsvGzWriter` (`shard_size_rows=10000`, deterministic `mtime=0` gzip) and `ShardedNoteChunkWriter` (`max_chunks_per_shard=5000`) stage all outputs into `.staging_<run_id>`, verify SHA-256 checksums, commit atomically into `data/processed_versions/12B.3.0_<run_id>/`, and update `active_version.json` last (cleaning staging dirs safely on error).
- **Backward-Compatible Readers (`ml/data_pipeline/feature_store_reader.py`, `run_pipeline.py`, `ml/branch_a_risk/data_loader.py`):** Transparently read and validate both legacy `5C.1.0` single-file stores and `12B.3.0` partitioned `csv_gz`/`npz` stores with SHA-256 verification, path-traversal protection (`assert_safe_relative_path`), and source-mixing rejection (`validate_source_isolation`). (Note: PyArrow/Parquet is not installed; `csv_gz` is the active sharded format.)
- **Phase 12C Preflight Hardening:** `ml/data_pipeline/run_pipeline.py` (`resolve_pipeline_storage_format`) defaults `--source mimic_iv` automatically to `csv_gz` (`partitioning.storage_format`) and isolated `data/processed_versions/` + `ml_artifacts/mimic_iv/` destinations while blocking overwrites to protected Phase 5C–9 synthetic directories. Bounded streaming (`ingestion.py`, `medication_normalizer.py`, `preprocess.py`) also defers and streams `diagnoses` and `prescriptions` chunk-by-chunk, and `docker-compose.yml` mounts `./data/processed` and `./data/processed_versions` alongside `./ml_artifacts` and `./data/reference` strictly `:ro`.

## Phase 13 Production Readiness, RAG & End-to-End Validation (Implemented)

- **Model Provenance & Skew Protection (`backend/app/services/model_registry.py`, `clinical_ml_service.py`, `GET /api/v1/models/metadata`):** Cross-checks serving feature schema hashes against saved LightGBM and LateFusionMLP metadata, asserts `(1, 93)` structured vector geometry before scoring, and attaches `model_version`, `preprocessing_version`, `feature_schema_hash`, `confidence_level`, `uncertainty_note`, and explicit limitations to `EndpointRiskOutput`.
- **Anonymized Prediction Ledger (`backend/app/services/prediction_history_service.py`, `GET /api/v1/predictions/history`):** Records sanitized execution metadata (`record_id`, calibrated probabilities, provenance, safety counts, zero PHI or clinical text) to configurable JSONL storage (`PREDICTION_HISTORY_PATH`) without mutating `medicortex_db`.
- **Grounded Offline Clinical Knowledge RAG (`ml/rag_knowledge/`, `backend/app/api/v1/rag.py`):** Indexes approved local documentation (`docs/*.md`, `ml/config/clinical_mappings.yaml`) and explicitly marked synthetic CSV fixtures (`data/reference/`) using deterministic hybrid TF-IDF + SVD retrieval, rejecting `data/raw/`/`patients`/`.env` paths, blocking prompt-injection/PHI queries, and returning strict `[chunk_id]` citations or `insufficient_evidence=true`.
- **Frontend Feature Completeness (`frontend/src/pages/`):** Exposes `PatientsPage`, `RagAssistantPage`, `PredictionHistoryPage`, `ModelInfoPage`, and `ProfileSettingsPage` integrated with FastAPI JWT/RBAC and React Router.
- **CI & Benchmark Profiling (`.github/workflows/ci.yml`, `ml/evaluation/phase13_benchmark.py`):** Automates Python offline unit tests (`backend/requirements.txt` + `ml/requirements-phase8.txt` with CPU PyTorch), frontend Vitest/lint/build, and Compose validation (`docker compose --env-file .env.example config -q`), and benchmarks warm inference, DB, and RAG latencies (`ml_artifacts/audits/phase_13/phase13_validation_report.json`).
