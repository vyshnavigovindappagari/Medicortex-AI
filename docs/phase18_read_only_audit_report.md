# MediCortex AI — Phase 18 Strict Read-Only End-to-End Audit Report

**Project Root:** `C:\Projects\Medicortex-AI`
**Audit Date:** 2026-12-15 (`Asia/Calcutta` / UTC+05:30)
**Audit Mode:** Strictly READ-ONLY (no source code, configuration, `.env`, database row, Alembic revision, checkpoint, or dataset was modified during Phase 18).
**Final Readiness Decision:** **`READY WITH DOCUMENTED LIMITATIONS`**

---

## 1. Executive Summary

| Audit Domain | Status | Evidence Summary |
|---|---|---|
| Phase 17 Architecture & Separation | **PASS** | Trained synthetic GraphSAGE+BPR vocabulary (`medication_vocabulary.json`, 8 drugs) is isolated from out-of-vocab FDA/CDSCO candidates (`model_score=null`). |
| FDA / CDSCO Evidence Integrity | **PARTIAL** | Adapters never fabricate approvals/dates/URLs (`sync_status='unavailable'` offline); however live sync has **not** been executed on PostgreSQL (`never_synced`, `0` approval rows). |
| Knowledge Graph & ML Safety Guard | **PASS** | All 7 allowlisted `relation_type` values enforced via `CHECK` + `validate_kg_edge_spec`; `assert_out_of_vocab_not_scored` prevents fabricated BPR scores; `SafetyScreener` runs independently. |
| Clinician Workflow Security & RBAC | **PARTIAL** | Authentication, `require_clinician_only` (`403` for Admin/Researcher), `401` on invalid JWT, justification/safety blocks, and `409` concurrency checks **PASS**; DB-level trigger immutability is **absent** (enforced at API/ORM layer only). |
| PostgreSQL Schema & Migrations | **PASS** | All 5 Phase 17 tables exist in `safety` (`4`) and `ehr` (`1`) with PK/FK/UNIQUE/CHECK constraints and `31` indexes; Alembic `d639f4f9eab3 (head)` matches `alembic check` (`0`). |
| Frontend / Backend Integration | **PASS** | `MedicationIntelligencePage.jsx`, `CandidateDecisionDialog.jsx`, `MedicationSafetyPage.jsx`, `Layout.jsx`, and `App.jsx` match live OpenAPI paths (`54` total, `7` Phase 17 routes). |
| Phase 1–16 Regression Coverage | **PASS** | Non-mutating Python unit (`115 passed`), frontend Vitest (`29 passed`), and `oxlint` (`0` errors) pass cleanly alongside live local `/api/v1/health` (`200`). |
| Data & Research Governance | **PASS** | Synthetic provenance (`is_synthetic=True`), `Medication Candidates (For Clinician Review)` label, non-prescribing notices, and zero real MIMIC-IV claims preserved. |
| Baseline Checksums & DB Preservation | **PASS** | `141/141` baseline checksums match `baseline_inventory.json`, `ENV_MATCH=True`, pre-audit/post-audit DB counts identical. |

**Overall Verdict:** **`READY WITH DOCUMENTED LIMITATIONS`** — Safe and technically sound for an academic local professor demonstration on synthetic data, subject to the documented non-clinical, offline-CDSCO, un-synced regulatory DB state, and application-layer audit-immutability caveats below.

---

## 2. Audit Scope and Safety Restrictions

During Phase 18:
- **Zero edits** were made to any backend, ML, frontend, test, migration, or `.env` file (verified via `141/141` SHA-256 baseline check and `ENV_MATCH=True`).
- **Zero database writes, truncations, resets, or Alembic `upgrade`/`downgrade` commands** were executed.
- Read-only checks only were performed (`pytest -p no:cacheprovider tests/unit -q`, `npm --prefix frontend test`, `npm --prefix frontend run lint`, `python -m pip check`, `docker compose config -q`, `alembic current`/`heads`/`check`, read-only SQL `SELECT` queries, and read-only HTTP `GET` probes against already-running local listeners on `127.0.0.1:8000` and `[::1]:5173`).

---

## 3. Phase 17 Architecture Verification

**Status:** **PASS**

- **Configuration (`backend/app/core/config.py`):** Exposes `FDA_API_KEY` (`repr=False`), `CDSCO_VERIFIED_PATH`, and `REGULATORY_HTTP_TIMEOUT_SECONDS = 8.0` via `Settings`, without embedding credentials.
- **Model & Vocab Isolation (`ml_artifacts/branch_b/medication_vocabulary.json`, `backend/app/services/medication_intelligence_service.py`):**
  - Type A (`existing_model_supported`) derives strictly from the 8 synthetic ingredients in `ml_artifacts/branch_b/medication_vocabulary.json` (`in_trained_model_vocab=True`, `model_ranking_status="supported"`, `is_synthetic=True`).
  - Type B (`newly_approved_evidence_supported`) and Type C (`insufficient_evidence`) retain `in_trained_model_vocab=False` and `model_ranking_status="unavailable_out_of_vocab"` (`_upsert_normalized_candidate` lines 224–262).
- **Non-Prescribing Framing:** `NON_CLINICAL_NOTICE`, `NON_PRESCRIBING_MED_DECISION_NOTICE`, and `CANDIDATE_OUTPUT_LABEL = "Medication Candidates (For Clinician Review)"` (`ml/branch_b_medication/config.py`) are preserved in responses.

---

## 4. FDA/CDSCO Evidence Verification

**Status:** **PARTIAL** *(Adapter safeguards PASS; live PostgreSQL synchronization against external registries NOT yet executed)*

- **FDA Adapter (`ml/medication_intelligence/adapters.py::FdaDrugsAtFdaAdapter`):**
  - Queries `https://api.fda.gov/drug/drugsfda.json` (`ORIG` + `AP` submissions) and optionally `https://api.fda.gov/drug/label.json` (`_fetch_label_details`), attaching `Drugs@FDA` URLs (`FDA_DAF_OVERVIEW_URL`), `approval_date` parsed cleanly (`_parse_fda_yyyymmdd`), and UTC `retrieved_at_utc`.
  - Any non-200 HTTP response, missing `results` list, or network exception returns `SourceSyncResult(..., sync_status="unavailable", error_message=...)` with `records=[]` (lines 181–204, 341–351).
- **CDSCO Adapter (`ml/medication_intelligence/adapters.py::CdscoApprovalAdapter`):**
  - Reads structured JSON only if an explicit `CDSCO_VERIFIED_PATH` file is configured; otherwise probes `https://cdsco.gov.in/...` and explicitly returns `sync_status="unavailable"` stating CDSCO lacks a machine-readable JSON API (lines 461–503) rather than scraping or fabricating approvals.
- **Deduplication (`build_canonical_key`, `deduplicate_normalized_medicines`):**
  - Reuses conservative `normalize_drug_name` (`ml/data_pipeline/medication_normalizer.py`) and merges duplicate `canonical_key` records while preserving jurisdiction-distinct approvals `(jurisdiction, application_or_doc_ref)`.
  - *Observed edge behavior (Low):* `DEFAULT_STRIP_TOKENS` strips `"hcl"`, `"sodium"`, `"tablet"`, etc., but not `"mesylate"`, `"besylate"`, or `"tartrate"`; conservative against over-merging distinct moieties, though salt-mismatched names rely on matching `openfda.generic_name`.
- **Freshness Handling & Live DB State (`safety.medication_evidence_sources`):**
  - PostgreSQL currently holds 3 seeded source rows (`fda_drugsfda`, `fda_label`, `cdsco_approvals`), **all with `sync_status='never_synced'`** created at `2026-12-14 23:59:41+05:30`, and `safety.medication_regulatory_approvals = 0`. Thus **no live FDA or CDSCO synchronization is claimed or verified** in the active DB.
  - Also noted: `ck_medication_evidence_sources_valid_sync_status` allows `'stale'`, but no background TTL transition marks old `'synced'` rows `'stale'`.
- **Five Candidate Classes Distinguishable:**
  1. FDA-approved (`jurisdiction='FDA'` inside `regulatory_approvals`)
  2. CDSCO-approved (`jurisdiction='CDSCO'` inside `regulatory_approvals`)
  3. Existing KG medicines (`candidate_category='existing_model_supported'`, `is_synthetic=True`)
  4. Newly discovered evidence-supported (`candidate_category='newly_approved_evidence_supported'`, `model_score=None`)
  5. Insufficient evidence (`candidate_category='insufficient_evidence'`, blocked from approval)

---

## 5. Knowledge Graph and ML Safety Verification

**Status:** **PASS**

- **7 Governed KG Relations (`ml/medication_intelligence/graph_extension.py::ALLOWED_KG_RELATION_TYPES` & PostgreSQL `ck_medication_kg_edges_valid_kg_relation_type`):**
  - Verified exact match across ML code and SQL `CHECK` constraint: `medication_active_ingredient`, `medication_approved_indication`, `medication_drug_class`, `medication_drug_interaction`, `medication_contraindication`, `medication_regulatory_approval`, `medication_evidence_source`.
  - `validate_kg_edge_spec` enforces non-empty target keys/labels/provenance and rejects `is_synthetic=True` with `is_verified=True` (lines 38–49).
- **Out-of-Vocab Scoring Guard (`assert_out_of_vocab_not_scored` + `_build_candidate_view`):**
  - `_build_candidate_view` lines 510–545 only reads `bpr_scores_by_ing` when `cand.in_trained_model_vocab and eff_ing_id is not None`; all other candidates execute `assert_out_of_vocab_not_scored(...)`, asserting `model_score is None`.
- **Independent Deterministic Safety Screening (`medication_intelligence_service.py` lines 547–559):**
  - Executes `screener.screen_candidate(...)` uniformly for Type A, B, and C candidates; unmapped candidates without `ingredient_id` explicitly map to `overall_category='unresolved'` with missing-data warnings.

---

## 6. Clinician Workflow Security Verification

**Status:** **PARTIAL** *(API RBAC, justification, safety gates, SHA-256 snapshotting, and optimistic concurrency PASS; DB-level trigger immutability is absent)*

- **Authentication & RBAC (`backend/app/api/deps.py`, `backend/app/api/v1/medication_reviews.py`, `backend/app/main.py`):**
  - `POST /api/v1/medication-reviews/{candidate_id}/decision` depends on `require_clinician_only = require_roles(UserRole.CLINICIAN)`.
  - `get_current_user` decodes signed JWT (`jwt.decode` enforcing `exp`, `sub`, `role`, `type=="access"` in `backend/app/core/security.py`), verifies DB user existence and `token_role == user.role`, and `get_current_active_user` blocks inactive users (`403`).
  - `Admin` and `Researcher` requests fail with HTTP `403`. Defense-in-depth `PermissionError` in `submit_clinician_medication_decision` also maps to `403` in `app/main.py` line 105.
  - Actor identity (`clinician_id`, `clinician_username`, `clinician_full_name`, `clinician_role`) is sourced strictly from `current_user` (and `MedicationDecisionCreate` sets `extra="forbid"`).
- **Policy Enforcement (`medication_review_decision_service.py` lines 49–110):**
  - Validates optional `subject_id` against `ehr.patients` (`422` if missing).
  - Enforces minimum 10-character trimmed `clinical_justification` for `"Approved"` and `"Rejected"`.
  - Blocks `"Approved"` when `evidence_completeness_status == "insufficient"`, `safety.overall_category == "unresolved"`, `safety.final_eligibility_decision == "flagged_excluded_severe"`, or when `safety.overall_category == "flagged"` without `warning_acknowledged=True`.
- **Concurrency & Snapshot Integrity (lines 89–163):**
  - Optional `expected_revision_number` raises `ConflictError` (`409`); unique index `uq_med_decision_patient_cand_rev` prevents duplicate revisions under concurrency (`IntegrityError -> 409 Conflict`).
  - Computes canonical JSON SHA-256 `evidence_snapshot_hash` alongside full `evidence_snapshot_json`.
- **Audit Immutability Finding (Medium):**
  - **Application & API layer:** Only `POST /{candidate_id}/decision` (`INSERT`) and `GET /history` exist; no `PUT`, `PATCH`, or `DELETE` endpoints exist, and updates append `revision_number = current_rev + 1` linked via `supersedes_decision_id`.
  - **Database layer:** Read-only PostgreSQL query confirmed **`TRIGGERS_DECISIONS: []`** (zero `BEFORE UPDATE OR DELETE` triggers on `ehr.medication_candidate_decisions`), and the ORM model retains `updated_at_utc` with `onupdate=func.now()` (`medication_intelligence.py` line 337). Direct SQL `UPDATE`/`DELETE` with application DB credentials (`medicortex_user`) is therefore not blocked at the PostgreSQL engine level.

---

## 7. Database Integrity Verification

**Status:** **PASS**

- **Alembic State (non-mutating CLI & SQL check):**
  - `public.alembic_version`: `d639f4f9eab3` (`revises: 43d9d8d3fcb8`).
  - `alembic current` -> `d639f4f9eab3 (head)`; `alembic heads` -> `d639f4f9eab3 (head)`; `alembic check` -> `No new upgrade operations detected.` (`exit 0`).
- **Five Phase 17 Tables Verified in `information_schema.table_constraints` & `pg_indexes` (`31` total indexes):**
  1. `safety.medication_evidence_sources` (`pk_medication_evidence_sources`, unique `source_key` index, check constraints `valid_source_jurisdiction`, `valid_sync_status`)
  2. `safety.medication_intelligence_candidates` (`pk_medication_intelligence_candidates`, unique `canonical_key` index, FK to `safety.drug_ingredients.ingredient_id` `ON DELETE SET NULL`, 3 check constraints)
  3. `safety.medication_regulatory_approvals` (`pk_medication_regulatory_approvals`, `uq_reg_approval_cand_juris_doc`, FKs to `candidate_id` `CASCADE` & `source_id` `RESTRICT`, 3 check constraints)
  4. `safety.medication_kg_edges` (`pk_medication_kg_edges`, `uq_med_kg_edge_cand_rel_target_prov`, `ix_med_kg_edges_cand_rel`, FK to `candidate_id` `CASCADE`, `valid_kg_relation_type` check constraint)
  5. `ehr.medication_candidate_decisions` (`pk_medication_candidate_decisions`, `uq_med_decision_patient_cand_rev`, `ix_med_decisions_patient_cand_created`, FKs to `candidate_id` `RESTRICT`, `public.users.user_id` `RESTRICT`, `ehr.patients.subject_id` `SET NULL`, `supersedes_decision_id` `SET NULL`, `valid_med_decision_status` check constraint)
- **PostgreSQL Table Row Counts (Pre-Audit == Post-Audit Read-Only Guarantee):**
  - `ehr.patients`: `1`
  - `ehr.admissions`, `clinical_measurements`, `clinical_notes`, `diagnoses`, `medications`, `clinician_reviews`, `medication_candidate_decisions`: `0`
  - `safety.drug_ingredients`, `ddi_rules`, `contraindication_rules`, `medication_regulatory_approvals`: `0`
  - `safety.medication_evidence_sources`: `3` (`fda_drugsfda`, `fda_label`, `cdsco_approvals`, all `never_synced`)
  - `safety.medication_intelligence_candidates`: `8` (`ing:synthwarfarin` .. `ing:synthibuprofen`, all `existing_model_supported`, seeded prior to Phase 18 at `2026-12-14 23:59:41+05:30`)
  - `safety.medication_kg_edges`: `8`
  - `public.users`: `4`

---

## 8. Frontend and Backend Integration Verification

**Status:** **PASS**

- **Live OpenAPI Verification (`GET http://127.0.0.1:8000/openapi.json`):** `54` registered paths, including all 7 Phase 17 paths:
  - `/api/v1/medication-intelligence/candidates` (`GET`)
  - `/api/v1/medication-intelligence/candidates/evaluate` (`POST`)
  - `/api/v1/medication-intelligence/candidates/{candidate_id}` (`GET`)
  - `/api/v1/medication-intelligence/sources/status` (`GET`)
  - `/api/v1/medication-intelligence/sources/sync` (`POST`)
  - `/api/v1/medication-reviews/{candidate_id}/decision` (`POST`)
  - `/api/v1/medication-reviews/history` (`GET`)
- **UI Wiring & Safeguards Verified by Inspection + Vitest (`MedicationIntelligence.test.jsx`):**
  - `MedicationIntelligencePage.jsx` loads sources, evaluates candidates for the active `ClinicalSessionContext` patient, and lists decision history; renders Type A/B/C badges, `Out-of-Vocab (N/A)` vs `BPR: ...`, safety badges, unavailable source alerts, and read-only RBAC notices when `user.role !== 'clinician'`.
  - `CandidateDecisionDialog.jsx` enforces client-side pre-validation (policy block for unresolved/insufficient/severe candidates, mandatory 10-char justification, caution acknowledgment checkbox, non-prescribing disclaimer, and two-step confirmation `Confirm Immutable Decision Submission`), backed by server-side `require_clinician_only` and policy checks.
  - `Layout.jsx`, `App.jsx`, and `MedicationSafetyPage.jsx` provide navigation to `/medication-intelligence`.
  - *Observed non-critical design detail (Medium/Low):* First call to `GET /candidates` (or `POST /candidates/evaluate`) lazily runs `ensure_default_sources()` and `ensure_existing_graph_candidates()` with `db.commit()` when tables are empty (`GET` mutation on initial cold start), and summary counters (`counts_by_type`, `counts_by_safety`) reflect unfiltered candidates while `total_candidates` reflects the active filters.

---

## 9. Phase 1–16 Regression Verification

**Status:** **PASS**

Inspected [router.py](file:///C:/Projects/Medicortex-AI/backend/app/api/v1/router.py), [clinical_ml_service.py](file:///C:/Projects/Medicortex-AI/backend/app/services/clinical_ml_service.py), [logging_config.py](file:///C:/Projects/Medicortex-AI/backend/app/core/logging_config.py), and executed read-only test suites covering Phases 1–16:
- Auth, JWT & RBAC (`test_security_rbac.py`, `AuthAndNavigation.test.jsx`) — preserved.
- Patient CRUD & temporal leakage rejection (`test_temporal_gatekeeper.py`, `ClinicalWorkflows.test.jsx`) — preserved.
- Branch A LightGBM/Bio_ClinicalBERT/Late-Fusion + calibration + Branch B GraphSAGE/BPR + `SafetyScreener` (`test_lightgbm_model.py`, `test_clinical_bert_model.py`, `test_graphsage_bpr.py`, `test_safety_screener.py`) — preserved.
- SHAP, Integrated Gradients (PHI redaction), GNNExplainer, Unified CDSS, RAG (prompt injection / 6-section output), Dashboard telemetry, History & UTC timestamps (`Phase15Enhancements.test.jsx`, `Phase16Dashboard.test.jsx`, `Phase16Complete.test.jsx`, `WorkspaceRedesignAndReview.test.jsx`, `test_phase15_narratives_and_cdss.py`, `test_phase16_1_dashboard_telemetry.py`, `test_phase16_complete.py`) — preserved.

---

## 10. Data Governance Verification

**Status:** **PASS**

- Synthetic Branch B candidates explicitly carry `is_synthetic=True`, `provenance_type='synthetic_model_vocab'`, and non-clinical notices.
- `DATA_SOURCE = "synthetic"` (`backend/app/core/config.py` line 52); PhysioNet MIMIC-IV credentialing and DUA remain pending; no real clinical dataset files were accessed or claimed.
- Output label remains `"Medication Candidates (For Clinician Review)"`; no autonomous prescribing, order placement, or clinical efficacy claims exist.

---

## 11. Test and Runtime Results (Executed Read-Only During Phase 18)

| Check | Exact Command | Result | Status |
|---|---|---|---|
| Python Unit Suite | `.\.venv312\Scripts\pytest.exe -p no:cacheprovider tests/unit -q` | **`115 passed, 12 warnings`** (`111.61s`) | **PASS** |
| Frontend Component Tests | `npm --prefix frontend test` | **`9 test files passed, 29 tests passed`** (`12.78s`) | **PASS** |
| Frontend Static Lint | `npm --prefix frontend run lint` | **`0 errors`**, `9` warnings (`oxlint`, `44` files) | **PASS** |
| Python Dependency Graph | `.\.venv312\Scripts\python.exe -m pip check` | `No broken requirements found.` (`exit 0`) | **PASS** |
| Docker Compose Parse | `docker compose config -q` | Valid (`exit 0`) | **PASS** |
| Alembic Non-Mutating Check | `alembic current; heads; check` | `d639f4f9eab3 (head)`, `No new upgrade operations detected.` | **PASS** |
| Live Local Backend Health | `GET http://127.0.0.1:8000/api/v1/health` | HTTP `200`, `database.connected=true`, `ehr:true`, `safety:true` | **PASS** |
| Live Local Frontend Availability | `GET http://localhost:5173/` | HTTP `200` (`MediCortex` shell served cleanly) | **PASS** |
| Live OpenAPI Spec Inspection | `GET http://127.0.0.1:8000/openapi.json` | HTTP `200`, `54` total paths (`7` Phase 17 routes present) | **PASS** |

---

## 12. 141-File Baseline & `.env` Integrity Verification

**Status:** **PASS**

Read-only verification against `ml_artifacts/audits/phase_12b_part3/baseline_inventory.json`:
- **Protected Baseline Files:** **`141/141` verified** (`MISMATCHES=[]`).
- **Root `.env` File:** **`ENV_MATCH=True`** (SHA-256 matches `env_sha256` recorded in `baseline_inventory.json`).
- **PostgreSQL Table Snapshot:** All 16 monitored `ehr.*`, `safety.*`, and `public.users` counts matched identically before and after Phase 18 checks (`ehr.patients = 1`).

---

## 13. Classified Findings & Issues

| Severity | Finding | Evidence & Location | Impact & Recommended Remediation |
|---|---|---|---|
| **Critical** | None identified. | — | — |
| **High** | None identified. | — | — |
| **Medium** | **Audit ledger immutability enforced at application/API layer only, not by PostgreSQL trigger/privilege** | `TRIGGERS_DECISIONS: []` on `ehr.medication_candidate_decisions`; model includes `updated_at_utc` `onupdate=func.now()` (`backend/app/models/medication_intelligence.py#L337`). | Any direct SQL connection using `medicortex_user` could run `UPDATE`/`DELETE`. Recommend adding a PostgreSQL `BEFORE UPDATE OR DELETE` trigger raising an exception (`RAISE EXCEPTION 'audit ledger is append-only'`) in a future migration. |
| **Medium** | **No live external FDA/CDSCO synchronization recorded in active PostgreSQL DB** | `safety.medication_evidence_sources` shows all 3 sources as `never_synced`; `safety.medication_regulatory_approvals = 0`. | Out-of-the-box demo starts with only the 8 synthetic Type A candidates until an Admin/Clinician triggers `/api/v1/medication-intelligence/sources/sync` (and CDSCO requires network/curated `CDSCO_VERIFIED_PATH`). Present transparently during demo. |
| **Medium** | **First `GET /candidates` lazily commits seed rows & filter counts show pre-filter totals** | `list_unified_candidates` calls `ensure_default_sources()` + `ensure_existing_graph_candidates()` with `db.commit()`, and computes `counts_by_type`/`counts_by_safety` before filtering (`medication_intelligence_service.py#L722-L793`). | Minor REST semantics/UX nuance: move seeding to startup/sync hook and decide explicitly whether summary cards reflect filtered vs. full cohort counts. |
| **Low** | **Stale status TTL & salt normalization completeness & secret scrubber list** | `'stale'` sync status in `MedicationEvidenceSource` has no expiry transition; `DEFAULT_STRIP_TOKENS` omits `mesylate`/`besylate`/`tartrate`; `logging_config.py#L50` `_active_secrets()` omits `FDA_API_KEY` (though `_KV_SECRET_RE` scrubs `api_key=...`). | Low operational impact; refine when real multi-source synchronization is scheduled regularly. |

---

## 14. NOT RUN Checks and Explicit Reasons

| Check | Status | Reason Not Run in Phase 18 |
|---|---|---|
| PostgreSQL Integration Suite (`pytest tests/integration`) | **NOT RUN** | Even with savepoint rollback (`phase17_db`), executing PostgreSQL `INSERT`/`rollback` tests advances database `SERIAL` sequences and writes test cache state if cache is enabled; skipped to uphold strict read-only guarantees *(Note: passed `22/22` in the preceding Phase 17 verification run)*. |
| Frontend Production Build (`npm --prefix frontend run build`) | **NOT RUN** | `vite build` writes/overwrites output bundles inside `frontend/dist/`; skipped to avoid mutating build artifacts *(passed cleanly prior to Phase 18)*. |
| Frontend NPM Registry Audit (`npm --prefix frontend audit`) | **NOT RUN** | Requires live outbound network access to `registry.npmjs.org` (`found 0 vulnerabilities` observed prior to Phase 18 with network bypass). |
| Alembic Migration Lifecycle (`downgrade`/`upgrade`) | **NOT RUN** | Strictly forbidden by Phase 18 rules ("Do not run Alembic downgrade or upgrade commands"). Non-mutating `current`/`heads`/`check` were executed and passed. |
| Interactive Browser UI Flow against Live Auth DB | **NOT RUN** | Signing in, clicking Sync, or submitting Clinician Approvals in the live UI writes rows into PostgreSQL and was excluded under read-only constraints. |

---

## 15. Final Readiness Assessment

- **Decision:** **`READY WITH DOCUMENTED LIMITATIONS`**
- **Rationale:** All automated unit/UI safety controls, Phase 1–17 endpoints, `141/141` baseline checksums, `.env` integrity, Alembic head parity (`d639f4f9eab3`), PostgreSQL constraints, and live local health/UI availability passed read-only inspection. The project is ready for an academic **local professor demonstration** as a research prototype provided the presenter explicitly states:
  1. Trained Branch A and Branch B predictions use **synthetic development fixtures (`is_synthetic=True`)**, pending PhysioNet MIMIC-IV approval.
  2. Live external regulatory synchronization has **not yet populated** `safety.medication_regulatory_approvals` in the local DB (`never_synced`), and CDSCO requires an approved machine-readable export (`CDSCO_VERIFIED_PATH`) due to the lack of a public CDSCO JSON API.
  3. Audit immutability on `ehr.medication_candidate_decisions` is enforced in **application logic and REST APIs**, with PostgreSQL database triggers recommended as future hardening.
