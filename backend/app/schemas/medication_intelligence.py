"""Pydantic v2 schemas for Phase 17 Medication Intelligence & Clinician Decision Workflow."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .clinical_support import PatientClinicalInput, SafetyRuleSourceMode

CandidateCategory = Literal[
    "existing_model_supported",
    "newly_approved_evidence_supported",
    "insufficient_evidence",
]
ModelRankingStatus = Literal["supported", "unavailable_out_of_vocab"]
JurisdictionType = Literal["FDA", "CDSCO"]
ApprovalStatusType = Literal["newly_approved", "previously_approved", "unknown"]
DecisionStatusType = Literal[
    "Pending Review",
    "Approved",
    "Rejected",
    "More Information Required",
]


class MedicationSourceSyncStatusRead(BaseModel):
    """Status and provenance of an external/verified regulatory medication source."""

    model_config = ConfigDict(from_attributes=True)

    source_id: int
    source_key: str
    source_name: str
    jurisdiction: str
    official_url: str | None = None
    documentation_url: str | None = None
    license_or_access_note: str
    sync_status: str
    last_attempt_at_utc: datetime | None = None
    last_successful_sync_at_utc: datetime | None = None
    last_error: str | None = None
    records_synced_count: int


class MedicationSourceSyncRequest(BaseModel):
    """Manual synchronization trigger options for authorized operators."""

    model_config = ConfigDict(extra="forbid")

    fda_limit: int = Field(default=8, ge=1, le=25)
    include_fda: bool = True
    include_cdsco: bool = True


class MedicationSourceSyncResponse(BaseModel):
    """Summary returned after a manual regulatory source synchronization attempt."""

    synced_at_utc: datetime
    sources: list[MedicationSourceSyncStatusRead]
    imported_candidates_count: int
    updated_candidates_count: int
    unavailable_sources: list[str]
    notice: str


class MedicationRegulatoryApprovalRead(BaseModel):
    """Jurisdiction-specific regulatory approval claim."""

    approval_id: int
    jurisdiction: JurisdictionType
    approval_status: ApprovalStatusType
    verification_status: str
    approval_date: date | None = None
    application_or_doc_ref: str
    official_source_url: str | None = None
    link_scope: Literal["record_specific", "general_listing", "unavailable"] = "record_specific"
    source_display_name: str = ""
    document_reference: str
    evidence_excerpt: str
    retrieved_at_utc: datetime
    source_key: str


class MedicationKgEdgeRead(BaseModel):
    """Provenance-tracked Medication Knowledge Graph relationship."""

    model_config = ConfigDict(from_attributes=True)

    edge_id: int
    relation_type: str
    target_node_type: str
    target_node_key: str
    target_node_label: str
    provenance_source: str
    evidence_url: str | None = None
    is_synthetic: bool
    is_verified: bool
    metadata_json: dict[str, Any] = Field(default_factory=dict)


class SafetyEvaluationSnapshot(BaseModel):
    """Independent deterministic safety screening output for one candidate."""

    overall_category: Literal["eligible", "flagged", "unresolved"]
    final_eligibility_decision: str
    ddi_status: str
    contraindication_status: str
    allergy_status: str
    severity: str | None = None
    explanation: list[str] = Field(default_factory=list)
    missing_clinical_information: list[str] = Field(default_factory=list)
    rule_source: str
    is_synthetic_rules: bool


class MedicationCandidateDecisionRead(BaseModel):
    """Immutable clinician review decision audit record."""

    decision_id: int
    candidate_id: int
    candidate_generic_name: str
    patient_reference: str
    subject_id: int | None = None
    assessment_identifier: str | None = None
    clinician_id: int
    clinician_username: str
    clinician_full_name: str
    clinician_role: str
    decision_status: DecisionStatusType
    clinical_justification: str
    warning_acknowledged: bool
    evidence_snapshot_json: dict[str, Any]
    evidence_snapshot_hash: str
    safety_review_status: str
    candidate_provenance: str
    model_version: str | None = None
    supersedes_decision_id: int | None = None
    revision_number: int
    non_prescribing_notice: str
    created_at_utc: datetime
    updated_at_utc: datetime


class UnifiedMedicationCandidateRead(BaseModel):
    """Unified medicine intelligence record separating Graph-ranked vs regulatory-evidence items."""

    candidate_id: int
    canonical_key: str
    ingredient_id: int | None = None
    generic_name: str
    brand_names: list[str] = Field(default_factory=list)
    active_ingredient: str
    drug_class: str | None = None
    dosage_forms: list[str] = Field(default_factory=list)
    routes: list[str] = Field(default_factory=list)
    approved_indications: list[str] = Field(default_factory=list)
    approved_icd_prefixes: list[str] = Field(default_factory=list)
    contraindications_summary: str = ""
    interactions_summary: str = ""
    candidate_category: CandidateCategory
    in_trained_model_vocab: bool
    model_ranking_status: ModelRankingStatus
    model_score: float | None = None
    model_version: str | None = None
    provenance_type: str
    is_synthetic: bool
    evidence_completeness_status: str
    inclusion_rationale: str
    graph_relationship_evidence: list[dict[str, Any]] = Field(default_factory=list)
    regulatory_approvals: list[MedicationRegulatoryApprovalRead] = Field(default_factory=list)
    kg_edges: list[MedicationKgEdgeRead] = Field(default_factory=list)
    safety_screening: SafetyEvaluationSnapshot
    missing_data_warnings: list[str] = Field(default_factory=list)
    current_decision: MedicationCandidateDecisionRead | None = None


class UnifiedMedicationCandidatesResponse(BaseModel):
    """Unified explorer response for Type A, B, and C candidates."""

    output_label: Literal["Medication Candidates (For Clinician Review)"]
    generated_at_utc: datetime
    patient_reference: str
    clinical_notice: str
    total_candidates: int
    counts_by_type: dict[str, int]
    counts_by_safety: dict[str, int]
    candidates: list[UnifiedMedicationCandidateRead]


class MedicationDecisionCreate(BaseModel):
    """Clinician-only payload to record a new immutable decision revision."""

    model_config = ConfigDict(extra="forbid")

    patient_reference: str = Field(min_length=1, max_length=128)
    subject_id: int | None = Field(default=None, ge=1)
    assessment_identifier: str | None = Field(default=None, max_length=128)
    decision_status: DecisionStatusType
    clinical_justification: str = Field(default="", max_length=4000)
    warning_acknowledged: bool = False
    expected_revision_number: int | None = Field(default=None, ge=0)
    patient_context: PatientClinicalInput | None = None


class MedicationDecisionHistoryResponse(BaseModel):
    """Paginated immutable clinician decision audit trail."""

    items: list[MedicationCandidateDecisionRead]
    total: int
    limit: int
    offset: int


class PatientMedicationSupportRequest(BaseModel):
    """Request to generate patient- and assessment-scoped medication candidates."""

    model_config = ConfigDict(extra="forbid")

    subject_id: int | None = Field(default=None, ge=1)
    patient_key: str = Field(default="session-patient-1", min_length=1, max_length=128)
    hadm_id: int | None = Field(default=None, ge=1)
    assessment_identifier: str | None = Field(default=None, max_length=64)
    top_k: int = Field(default=5, ge=1, le=10)
    rule_source_mode: SafetyRuleSourceMode = "auto"
    patient: PatientClinicalInput


class PatientScopedCandidateRead(BaseModel):
    """Patient-specific medication candidate strictly tied to one assessment."""

    patient_candidate_id: int
    patient_assessment_id: int
    candidate_id: int
    patient_key: str
    subject_id: int | None = None
    ingredient_id: int | None = None
    generic_name: str
    active_ingredient: str
    candidate_source: Literal["model_supported", "evidence_supported"]
    in_trained_model_vocab: bool
    model_score: float | None = None
    model_version: str | None = None
    model_provenance: str
    patient_rationale: str
    supporting_context: dict[str, Any] = Field(default_factory=dict)
    kg_evidence: list[dict[str, Any]] = Field(default_factory=list)
    safety_status: Literal["eligible", "flagged", "unresolved"]
    safety_screening: SafetyEvaluationSnapshot
    regulatory_evidence: list[MedicationRegulatoryApprovalRead] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    is_synthetic: bool
    generated_at_utc: datetime
    current_decision: MedicationCandidateDecisionRead | None = None


class PatientMedicationAssessmentSummary(BaseModel):
    """Summary entry for a patient's historical medication support assessments."""

    assessment_id: int
    assessment_uuid: str
    patient_key: str
    subject_id: int | None = None
    hadm_id: int | None = None
    context_status: Literal["sufficient", "partial_context", "unresolved_insufficient_context"]
    candidate_count: int
    is_synthetic: bool
    created_at_utc: datetime


class PatientMedicationAssessmentRead(BaseModel):
    """Complete patient-scoped medication decision support assessment."""

    assessment_id: int
    assessment_uuid: str
    patient_key: str
    subject_id: int | None = None
    hadm_id: int | None = None
    output_label: Literal["Medication Candidates (For Clinician Review)"]
    context_status: Literal["sufficient", "partial_context", "unresolved_insufficient_context"]
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    data_availability: dict[str, Any] = Field(default_factory=dict)
    missing_information: list[str] = Field(default_factory=list)
    leakage_checks_passed: bool
    is_synthetic: bool
    clinical_notice: str
    empty_state_reason: str | None = None
    counts_by_source: dict[str, int] = Field(default_factory=dict)
    counts_by_safety: dict[str, int] = Field(default_factory=dict)
    candidates: list[PatientScopedCandidateRead] = Field(default_factory=list)
    created_at_utc: datetime


class PatientScopedDecisionRequest(BaseModel):
    """Clinician-only decision tied to a patient-scoped candidate and assessment."""

    model_config = ConfigDict(extra="forbid")

    assessment_id: int = Field(ge=1)
    patient_key: str = Field(min_length=1, max_length=128)
    subject_id: int | None = Field(default=None, ge=1)
    decision_status: DecisionStatusType
    clinical_justification: str = Field(default="", max_length=4000)
    warning_acknowledged: bool = False
    expected_revision_number: int | None = Field(default=None, ge=0)
