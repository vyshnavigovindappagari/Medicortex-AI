# MediCortex AI — Phase 17 Medication Intelligence Architecture

**Project:** MediCortex AI: A Multimodal and Explainable Framework for Patient-Centric Clinical Risk Assessment and Medication Decision Support
**Phase:** 17 — Evidence-Based Medication Intelligence & Clinician-in-the-Loop Approval System
**Governance Notice:** The frozen Branch B GraphSAGE+BPR checkpoint was trained on synthetic development fixtures (`is_synthetic=True`; 8 synthetic drug vocabulary entries). Newly integrated FDA/CDSCO evidence records preserve real regulatory provenance (`provenance_type='verified_regulatory_evidence'`) without altering trained ML weights or claiming clinical validation.

---

## 1. Architectural Separation: Trained Graph Vocab vs. Verified Regulatory Intelligence

A core scientific integrity requirement in Phase 17 is keeping learned model outputs strictly separated from externally synced regulatory evidence:

| Candidate Category | Origin | `in_trained_model_vocab` | `model_ranking_status` | `model_score` | Safety Screening |
|---|---|---|---|---|---|
| `existing_model_supported` (Type A) | Frozen Branch B `medication_vocabulary.json` (`8` synthetic ingredient IDs) | `true` | `supported` | GraphSAGE+BPR continuous score | Deterministic `SafetyScreener` (`eligible`, `flagged`, or `unresolved`) |
| `newly_approved_evidence_supported` (Type B) | Official FDA Drugs@FDA / Label APIs or verified CDSCO registry snapshots | `false` | `unavailable_out_of_vocab` | `null` (never fabricated) | Deterministic `SafetyScreener` + unmapped `unresolved` disclosure |
| `insufficient_evidence` (Type C) | Unverified, incomplete, or unreachable external entries | `false` | `unavailable_out_of_vocab` | `null` | `unresolved` (blocked from clinician `Approved` transition) |

Runtime scoring guard (`ml/medication_intelligence/graph_extension.py::assert_out_of_vocab_not_scored`) raises a `ValueError` if any out-of-vocabulary candidate attempts to emit a numerical GraphSAGE+BPR score.

---

## 2. Regulatory Evidence Adapters (`ml/medication_intelligence/adapters.py`)

External sources are queried via explicit, fail-closed adapters:

1. **U.S. FDA Drugs@FDA & Label API (`FdaDrugsAtFdaAdapter`)**
   - Queries `https://api.fda.gov/drug/drugsfda.json` and optionally enriches indications, contraindications, and interactions via `https://api.fda.gov/drug/label.json` (using optional `FDA_API_KEY` from `Settings`).
   - Attaches direct Drugs@FDA reference links (`https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=...`), `application_or_doc_ref`, `approval_date`, `evidence_excerpt`, and `retrieved_at_utc`.
2. **CDSCO Official Approved New Drugs Registry (`CdscoApprovalAdapter`)**
   - Supports live official verification or local verified snapshot configuration (`CDSCO_VERIFIED_PATH`).
   - Returns `sync_status='unavailable'` with explicit error diagnostics when offline, unreachable, or without a verified snapshot — never inventing approval records.
3. **Canonical Deduplication (`build_canonical_key`, `deduplicate_normalized_medicines`)**
   - Reuses `ml.data_pipeline.medication_normalizer.normalize_drug_name` (consolidating salt/dosage-form variants present in `DEFAULT_STRIP_TOKENS`, e.g., `NOVELINIB HCL` and `NOVELINIB TABLET`, into `ing:novelinib`) while merging FDA and CDSCO approval arrays onto a single normalized candidate record.

---

## 3. Knowledge Graph Schema Extension (`safety.medication_kg_edges`)

Rather than mutating the frozen `HeteroGraphSAGEBPR` PyTorch Geometric training graph or `medication_vocabulary.json`, verified regulatory and safety relationships are persisted in PostgreSQL (`safety.medication_kg_edges`) across 7 governed `ALLOWED_KG_RELATION_TYPES` validated in `ml/medication_intelligence/graph_extension.py`:

- `medication_active_ingredient`
- `medication_approved_indication`
- `medication_drug_class`
- `medication_drug_interaction`
- `medication_contraindication`
- `medication_regulatory_approval`
- `medication_evidence_source`

Invariants enforced by `validate_kg_edge_spec`:
- Only allowlisted `relation_type` values are accepted.
- Non-empty `target_node_key`, `target_node_label`, and `provenance_source` are required.
- Synthetic records (`is_synthetic=True`) cannot be marked `is_verified=True`.

---

## 4. Database Schema Additions (Alembic Revision `d639f4f9eab3`)

Added incrementally over `43d9d8d3fcb8` without modifying existing `ehr` / `safety` / `public` rows:

| Schema | Table | Purpose |
|---|---|---|
| `safety` | `medication_evidence_sources` | Sync metadata, jurisdiction (`FDA`, `CDSCO`, `CLINICAL_REFERENCE`), `sync_status`, timestamps, error logs |
| `safety` | `medication_intelligence_candidates` | Deduplicated candidate master records (`canonical_key`), Type A/B/C status, provenance, indications, safety summaries |
| `safety` | `medication_regulatory_approvals` | Multi-jurisdiction official approvals linked to candidates (`jurisdiction`, `approval_status`, `verification_status`, URLs, document references) |
| `safety` | `medication_kg_edges` | Provenance-tracked Knowledge Graph extension edges per candidate |
| `ehr` | `medication_candidate_decisions` | Append-only immutable clinician decision audit ledger with SHA-256 `evidence_snapshot_hash`, `revision_number`, and `supersedes_decision_id` |

---

## 5. Backend Services & API Surface

- **`/api/v1/medication-intelligence` (`backend/app/api/v1/medication_intelligence.py`):**
  - `GET /candidates` — List unified Type A/B/C candidates (`existing_model_supported`, `newly_approved_evidence_supported`, `insufficient_evidence`).
  - `POST /candidates/evaluate` — Evaluate unified candidates against a pre-index `PatientClinicalInput` snapshot (running Branch B GraphSAGE+BPR for Type A and `SafetyScreener` for all candidates).
  - `GET /candidates/{candidate_id}` — Detailed provenance, regulatory approvals, KG edges, safety report, and latest clinician decision.
  - `GET /sources/status` — Regulatory source availability/sync status.
  - `POST /sources/sync` — Protected (`require_clinical_writer`: `Admin` / `Clinician`, rate-limited `10/60s`) manual sync trigger.
- **`/api/v1/medication-reviews` (`backend/app/api/v1/medication_reviews.py`):**
  - `POST /{candidate_id}/decision` — Protected strictly by `require_clinician_only` (`UserRole.CLINICIAN` exclusively -> `Admin` and `Researcher` receive HTTP `403`).
  - `GET /history` — Filterable audit ledger across `patient_reference`, `clinician_id`, `decision_status`, `candidate_id`, `date_from`, `date_to`, and pagination (`limit`, `offset`).
