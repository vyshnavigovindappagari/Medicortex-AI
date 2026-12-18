# MediCortex AI — Patient-Centric Medication Decision Support Redesign Report

**Project:** MediCortex AI (*A Multimodal and Explainable Framework for Patient-Centric Clinical Risk Assessment and Medication Decision Support*)
**Workspace:** `C:\Projects\Medicortex-AI`
**Scope:** Synthetic & Local Engineering Release Candidate (No real MIMIC-IV data accessed; no clinical validation claims)

---

## 1. Executive Summary

The MediCortex AI medication workflow has been redesigned from a disconnected global-catalog explorer into a **patient-centric, assessment-scoped** clinical decision support pipeline across PostgreSQL, FastAPI, and React/Tailwind:

- **Patient Selection & Clinical Context Hydration:** Selecting a registered EHR patient fetches validated pre-index clinical context via `GET /api/v1/patients/{subject_id}/clinical-context`, hydrates `ClinicalSessionContext`, and clears stale cross-patient state (`lastPatientAssessment`, cached risk/med/XAI results).
- **Assessment-Scoped Candidate Generation:** `POST /api/v1/patient-medication-support/assessments` persists one immutable patient-scoped assessment (`ehr.patient_medication_assessments`) and its candidate rows (`ehr.patient_medication_candidates`), evaluating all validated clinical inputs (demographics, pre-index vital signs/labs, diagnoses, historical medications, allergy status, and notes) before linking either trained GraphSAGE/BPR candidates or validated regulatory evidence candidates.
- **No Global Catalog Fallback:** If an individual patient's clinical context yields no validated candidates, `MedicationSafetyPage.jsx` displays an explicit structured empty/unresolved state (`empty_state_reason` + evaluated observations) and never falls back to the global medicine list.
- **Global Catalog Separation:** `/medication-intelligence` was moved out of primary clinician navigation in `frontend/src/components/Layout.jsx` into **Settings & Activity → `Regulatory Catalog (Research)`** restricted to `admin` and `researcher` roles, while `MedicationIntelligencePage.jsx` explicitly identifies itself as the Global Regulatory Catalog Explorer.
- **PostgreSQL Append-Only Protection & Preserved History:** All 4 pre-existing Phase 17 rows in `ehr.medication_candidate_decisions` were preserved via nullable foreign keys (`patient_assessment_id`, `patient_candidate_id`), and PostgreSQL triggers (`trg_medication_candidate_decisions_append_only`, `trg_medication_candidate_decisions_no_truncate`) enforce append-only immutability at the database level.

---

## 2. Safeguards Implemented & Verified

| # | Safeguard Requirement | Verified Implementation |
|---|---|---|
| 1 | Evaluate all validated context (vitals/labs, diagnoses, meds, allergies, notes); missing != absent/normal | `_evaluate_patient_clinical_context` evaluates vitals/labs & abnormal observations even without diagnoses/meds/notes; `sanitizePatientPayload` preserves `[]` (NKDA) vs `null` (undocumented) |
| 2 | Validated ICD/medication matching only (no unvalidated keyword matching for FDA/CDSCO indications) | `_screen_candidate_for_patient` & indication matching restrict evidence candidates to `approved_icd_prefixes_json` + `verified_official` regulatory approvals or direct normalized patient medication names |
| 3 | Strict backend patient & assessment ownership enforcement | `_resolve_and_validate_patient_scope`, `GET /assessments/{assessment_id}`, `GET /patients/{patient_key}/assessments`, and `POST /candidates/{patient_candidate_id}/decision` enforce matching `patient_key`/`subject_id` (returning `403`/`404` on mismatch) |
| 4 | Preserve 4 existing Phase 17 clinician decision rows via nullable incremental FKs | `MedicationCandidateDecision.patient_assessment_id` & `patient_candidate_id` are nullable; verified `SELECT COUNT(*) FROM ehr.medication_candidate_decisions` = `4` after upgrade |
| 5 | PostgreSQL append-only protection on `ehr.medication_candidate_decisions` | Trigger function `ehr.prevent_decision_mutation()` + `BEFORE UPDATE OR DELETE` and `BEFORE TRUNCATE` triggers block mutation; verified via direct SQL rollback test & PostgreSQL integration test |
| 6 | Keep GraphSAGE+BPR weights & 8-drug synthetic vocab unchanged; out-of-vocab `model_score=null` | Saved checkpoints untouched; out-of-vocabulary evidence candidates strictly retain `model_score = null` (`Out-of-Vocab (model_score=null)`) |
| 7 | Separate Global Regulatory Catalog from Patient-Centric Medication Support | `/medication-intelligence` restricted to `['admin', 'researcher']` under `Regulatory Catalog (Research)`; `/medications` never falls back to global catalog |
| 8 | Incremental verification after each phase | Verified ORM unit tests, patient-centric unit tests, integration tests, and Vitest suite after edits |
| 9 | Preserve `.env`, datasets, checkpoints, `ehr.patients`, and 141 baseline checksums | Verified `141/141` baseline checksums, `ENV_MATCH=True`, `ehr.patients = 1`, `pip check` clean |
| 10 | Local + synthetic-only development; no real MIMIC-IV claims or clinical validation claims | Synthetic notices preserved across backend payloads and UI disclaimers |

---

## 3. Architecture & Modified / Created Files

### Database & Alembic Migration (`d2419a361c84 (head)`)
- **Modified:** `backend/app/models/medication_intelligence.py`
  - Added `PatientMedicationAssessment` (`ehr.patient_medication_assessments`) and `PatientMedicationCandidate` (`ehr.patient_medication_candidates`).
  - Added nullable `patient_assessment_id` and `patient_candidate_id` to `MedicationCandidateDecision`; removed `onupdate=func.now()` from `updated_at_utc`.
- **Modified:** `backend/app/models/__init__.py` & `backend/alembic/env.py`
  - Registered new ORM models and included `fk_patient_medication_assessments_created_by_user_id_users` in `include_object`.
- **Created:** `backend/alembic/versions/20261215_1823_d2419a361c84_patient_centric_medication_assessments_.py`
  - Adds the new tables, nullable foreign keys, `ehr.prevent_decision_mutation()`, `trg_medication_candidate_decisions_append_only`, and `trg_medication_candidate_decisions_no_truncate`.

### Backend Schemas, Services & APIs
- **Modified:** `backend/app/schemas/patient.py` (`PatientClinicalContextRead`), `backend/app/services/patient_service.py` (`get_patient_clinical_context`), `backend/app/api/v1/patients.py` (`GET /api/v1/patients/{subject_id}/clinical-context`).
- **Modified:** `backend/app/schemas/medication_intelligence.py` (`PatientMedicationSupportRequest`, `PatientScopedCandidateRead`, `PatientMedicationAssessmentSummary`, `PatientMedicationAssessmentRead`, `PatientScopedDecisionRequest`).
- **Created:** `backend/app/services/patient_medication_service.py` (`_resolve_and_validate_patient_scope`, `_evaluate_patient_clinical_context`, `_screen_candidate_for_patient`, `generate_patient_medication_assessment`, `get_patient_medication_assessment`, `list_patient_medication_assessments`, `submit_patient_scoped_decision`).
- **Created:** `backend/app/api/v1/patient_medication_support.py` & **Modified:** `backend/app/api/v1/router.py` (mounted under `/api/v1/patient-medication-support`).

### Frontend State, Pages & Navigation
- **Modified:** `frontend/src/api/services.js` (`patientsCrudService.getClinicalContext`, `patientMedicationSupportService`).
- **Modified:** `frontend/src/utils/clinicalDefaults.js` (`sanitizePatientPayload` preserves explicit NKDA `[]` instead of collapsing to `null`).
- **Modified:** `frontend/src/context/ClinicalSessionContext.jsx` (`lastPatientAssessment`, `patientContextMeta`, `hydratePatientRecordContext`, cross-patient reset in `selectPatientRecord`).
- **Modified:** `frontend/src/pages/PatientsPage.jsx` (`Open Assessment` & `Medication Support` hydrate pre-index patient clinical context).
- **Modified:** `frontend/src/pages/MedicationSafetyPage.jsx` (Patient Context Header, Patient-Specific Assessment candidates, collapsed-by-default `View Regulatory Evidence`, `CandidateDecisionDialog`, explicit empty state without catalog fallback).
- **Modified:** `frontend/src/components/Layout.jsx` (`Regulatory Catalog (Research)` separated under `Settings & Activity` for `admin`/`researcher` only).
- **Modified:** `frontend/src/pages/MedicationIntelligencePage.jsx` (explicit `Global Regulatory Catalog Explorer (Research & Reference)` framing).

### Automated Tests Created
- `tests/unit/test_patient_centric_medications.py` (patient context evaluation, undocumented allergy safety gating, ownership checks)
- `tests/integration/test_patient_centric_medication_support.py` (end-to-end PostgreSQL patient isolation, 403/404 enforcement, out-of-vocab `model_score=null`, PostgreSQL append-only trigger rejection)
- `frontend/src/__tests__/PatientCentricMedications.test.jsx` (patient context hydration, collapsed evidence toggle, `Out-of-Vocab (model_score=null)`, role nav isolation, explicit empty state)

---

## 4. Verification Results (All Run After Final Edits)

| Verification Check | Command / Target | Outcome | Details |
|---|---|---|---|
| Backend Unit Suite | `.\.venv312\Scripts\pytest.exe tests/unit -q` | **PASS** | `120 passed, 12 warnings in 110.03s` |
| Backend Integration Suite | `.\.venv312\Scripts\pytest.exe tests/integration -v` | **PASS** | `23 passed, 8 warnings in 31.19s` |
| Patient-Centric Integration | `pytest tests/integration/test_patient_centric_medication_support.py -v` | **PASS** | `1 passed` (covered inside full integration suite too) |
| Frontend Unit / Component Suite | `npm --prefix frontend test` | **PASS** | `11 test files passed (11), 35 tests passed (35)` |
| Frontend Lint | `npm --prefix frontend run lint` | **PASS** | `0 errors, 10 warnings` across 48 files |
| Frontend Production Build | `npm --prefix frontend run build` | **PASS** | `built in 1.12s` |
| Alembic Migration State | `alembic -c backend/alembic.ini current` & `check` | **PASS** | `d2419a361c84 (head)`, `No new upgrade operations detected.` |
| PostgreSQL Append-Only Trigger | Direct SQL mutation test + PostgreSQL integration test | **PASS** | `UPDATE` and `DELETE` on `ehr.medication_candidate_decisions` rejected by `ehr.prevent_decision_mutation()` |
| Preserved Live DB Records | PostgreSQL read-only query | **PASS** | `ehr.patients = 1`, `ehr.medication_candidate_decisions = 4`, `ehr.patient_medication_assessments = 0` |
| Live Backend Health & OpenAPI | `http://127.0.0.1:8000/api/v1/health` & `/openapi.json` | **PASS** | PostgreSQL `connected: True` (`ehr: True`, `safety: True`); all 5 new routes active |
| Protected Baseline & Dependencies | `baseline_inventory.json` & `python -m pip check` | **PASS** | `141/141` hashes match, `ENV_MATCH=True`, `No broken requirements found.` |
| Live Chrome DevTools UI Capture | `http://localhost:5173` via Chrome DevTools MCP | **BLOCKED** | Chrome remote debugging not enabled (`DevToolsActivePort` missing at `C:\Users\Vyshnavi Royal\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`); UI verified via automated Vitest suites (`35/35`) |

---

## 5. Known Constraints & Operational Notes

1. **Synthetic Development Scope:** All models, rules, and seeded EHR patient records remain synthetic development fixtures (`is_synthetic: true`). Real MIMIC-IV / MIMIC-IV-Note integration awaits PhysioNet credentialing approval.
2. **Browser Screenshot Capture:** Live Chrome DevTools screenshots could not be captured because remote debugging was not active in the local Chrome profile (`chrome://inspect/#remote-debugging`). To perform an interactive Chrome visual walkthrough later, enable Chrome remote debugging and reload `http://localhost:5173`.
