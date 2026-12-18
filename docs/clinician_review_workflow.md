# MediCortex AI — Clinician-in-the-Loop Medication Review Workflow

**Scope:** Phase 17 Medication Candidate Review & Immutable Decision Audit Ledger (`ehr.medication_candidate_decisions`)
**Safety Boundary:** All MediCortex AI medication outputs are **decision-support recommendations for clinician review** (`Medication Candidates (For Clinician Review)`) and **never trigger automatic prescribing**.

---

## 1. Strict Role-Based Access Control (RBAC)

| Role | Explore Candidates & Evidence (`GET` / `POST evaluate`) | Inspect Decision History (`GET /history`) | Sync Official Sources (`POST /sources/sync`) | Submit Approve / Reject / More Info (`POST /{id}/decision`) |
|---|---|---|---|---|
| **Clinician** (`clinician`) | Allowed | Allowed | Allowed | **Allowed (HTTP `201`)** |
| **Admin** (`admin`) | Allowed | Allowed | Allowed | **Denied (`403 Forbidden`)** |
| **Researcher** (`researcher`) | Allowed | Allowed | Denied (`403`) | **Denied (`403 Forbidden`)** |
| Unauthenticated / Invalid JWT | Denied (`401`) | Denied (`401`) | Denied (`401`) | **Denied (`401`)** |

Enforced in both backend dependencies (`backend/app/api/deps.py::require_clinician_only`), domain service validation (`medication_review_decision_service.py`), and UI controls (`MedicationIntelligencePage.jsx` hides decision buttons for non-clinicians and renders an explicit RBAC notice).

---

## 2. Allowed Clinician Decisions & Policy Guards

Clinicians record one of three structured decisions via `MedicationDecisionCreate`:

1. **`Approved`**
   - **Mandatory justification:** Non-empty `clinical_justification` of at least `10` characters.
   - **Evidence completeness check:** Blocked if `evidence_completeness_status == 'insufficient'`.
   - **Deterministic safety screening blocks:**
     - Blocked if `safety_screening.overall_category == 'unresolved'` (missing `ingredient_id` or missing clinical/rule coverage — clinicians must gather missing data or record `More Information Required` / `Rejected`).
     - Blocked if `safety_screening.final_eligibility_decision == 'flagged_excluded_severe'` (major/contraindicated DDI or severe contraindication).
     - Blocked if `safety_screening.overall_category == 'flagged'` unless `warning_acknowledged=True` is explicitly submitted.
2. **`Rejected`**
   - **Mandatory justification:** Non-empty `clinical_justification` of at least `10` characters.
   - Allowed across any safety or evidence category to document why a candidate should not be pursued.
3. **`More Information Required`**
   - Permitted for unresolved, incomplete, or pending clinical workup scenarios to document follow-up needs.

---

## 3. Two-Step Confirmation & Immutable Revision History

In the frontend (`CandidateDecisionDialog.jsx`):
1. The clinician inspects regulatory approvals, Knowledge Graph links, GraphSAGE+BPR status (or `Out-of-Vocab (N/A)`), deterministic safety screening warnings, and policy notices.
2. Submitting opens an explicit confirmation gate (`Confirm Immutable Decision Submission`) summarizing the candidate, decision, justification, and warning acknowledgment before issuing `POST /api/v1/medication-reviews/{candidate_id}/decision`.

In PostgreSQL (`ehr.medication_candidate_decisions`):
- **Append-only revisions:** Updating a decision for the same `(candidate_id, patient_reference)` creates a new row with incremented `revision_number` and `supersedes_decision_id` pointing to the prior `decision_id`. Existing rows are never overwritten or deleted.
- **Optimistic concurrency guard:** Optional `expected_revision_number` detects concurrent clinician updates and rejects stale writes with HTTP `409 Conflict` (`ConflictError`).
- **Cryptographic evidence snapshot:** Each row stores `evidence_snapshot_json` plus its canonical SHA-256 `evidence_snapshot_hash`, capturing the candidate provenance, regulatory approvals, model score/status, and safety screening state at decision time.

---

## 4. UI Navigation & Integration

- Dedicated explorer route: **`/medication-intelligence`** (`Medication Intelligence` under *Clinical Intelligence* in `Layout.jsx`).
- Cross-link from **`/medications`** (`Medication Decision Support`) allowing seamless transition from patient-specific Branch B screening to multi-source regulatory candidate review.
- Embedded filterable audit table on `/medication-intelligence` displaying patient reference, clinician identity, role badge, revision number, timestamp (local + UTC), SHA-256 snapshot prefix, and clinical justification.
