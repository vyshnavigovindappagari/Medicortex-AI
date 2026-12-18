"""Pydantic v2 request and response schemas for Phase 9 ML, Safety, XAI, and CDSS APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskEndpoint = Literal["mortality", "readmission_30d"]
RiskTaskSelection = Literal["mortality", "readmission_30d", "both"]
SafetyRuleSourceMode = Literal["auto", "postgresql", "synthetic_reference"]


class PreIndexDiagnosisInput(BaseModel):
    """Pre-index clinical diagnosis input guarded against billing & future leakage."""

    model_config = ConfigDict(extra="forbid")

    icd_code: str = Field(min_length=1, max_length=32)
    recorded_time: datetime | None = None
    is_billing_code: bool = False


class HistoricalMedicationInput(BaseModel):
    """Historical or active medication input guarded against post-index leakage."""

    model_config = ConfigDict(extra="forbid")

    ingredient_id: int | None = Field(default=None, ge=1)
    drug_name: str | None = Field(default=None, max_length=255)
    starttime: datetime | None = None
    is_historical: bool = True
    dose_mg: float | None = Field(default=None, gt=0)
    route: str | None = Field(default=None, max_length=32)


class ClinicalMeasurementInput(BaseModel):
    """Timestamped pre-index vital or laboratory measurement."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description="Canonical vital/lab name (heart_rate, systolic_bp, respiratory_rate, temperature, spo2, creatinine, glucose, sodium, hematocrit, wbc, inr)."
    )
    value: float
    charttime: datetime | None = None
    unit: str | None = Field(default=None, max_length=32)


class PatientClinicalInput(BaseModel):
    """Validated patient clinical snapshot for retrospective-safe inference (no identifiers in learned ML)."""

    model_config = ConfigDict(extra="forbid")

    age_at_admission: float | None = Field(default=60.0, ge=18.0, le=120.0)
    gender: Literal["M", "F", "OTHER"] | None = None
    is_age_89_plus: bool = False
    has_icu_stay: bool = False
    icu_stay_count: int = Field(default=0, ge=0, le=20)
    admission_time: datetime | None = None
    prediction_index_time: datetime | None = None

    # Pre-index clinical measurements (either summary dict or timestamped measurements)
    vitals_and_labs: dict[str, float | None] = Field(default_factory=dict)
    timestamped_measurements: list[ClinicalMeasurementInput] = Field(default_factory=list)
    pre_index_diagnoses: list[PreIndexDiagnosisInput] = Field(default_factory=list)
    historical_medications: list[HistoricalMedicationInput] = Field(default_factory=list)

    # Optional pre-index note text (never echoed back raw in API responses or logs)
    clinical_note_text: str | None = Field(default=None, max_length=20000)
    note_charttime: datetime | None = None
    note_is_discharge_summary: bool = False

    # Safety-screening clinical state fields
    active_ingredient_ids: list[int] | None = None
    known_allergy_classes: list[str] | None = None
    candidate_dose_mg: float | None = Field(default=None, gt=0)
    candidate_route: str | None = Field(default=None, max_length=32)

    @model_validator(mode="after")
    def validate_temporal_integrity(self) -> "PatientClinicalInput":
        idx_t = self.prediction_index_time
        if idx_t is not None:
            if self.admission_time is not None and idx_t < self.admission_time:
                raise ValueError("prediction_index_time cannot precede admission_time.")
            for meas in self.timestamped_measurements:
                if meas.charttime is not None and meas.charttime >= idx_t:
                    raise ValueError(
                        f"Temporal leakage rejected: measurement '{meas.name}' charttime >= prediction_index_time."
                    )
            for diag in self.pre_index_diagnoses:
                if diag.recorded_time is not None and diag.recorded_time >= idx_t:
                    raise ValueError(
                        f"Temporal leakage rejected: diagnosis '{diag.icd_code}' recorded_time >= prediction_index_time."
                    )
            for med in self.historical_medications:
                if med.starttime is not None and med.starttime >= idx_t:
                    raise ValueError(
                        "Temporal leakage rejected: medication starttime >= prediction_index_time."
                    )
            if self.note_charttime is not None and self.note_charttime >= idx_t:
                raise ValueError(
                    "Temporal leakage rejected: clinical note charttime >= prediction_index_time."
                )
        return self


class PatientValidationResponse(BaseModel):
    """Structured clinical-input readiness & leakage-check response."""

    valid: bool
    normalized_feature_summary: dict[str, Any]
    missing_clinical_fields: list[str]
    leakage_checks_passed: bool
    is_synthetic_model_context: bool
    clinical_notice: str


class RiskPredictionRequest(BaseModel):
    """Request for mortality and/or 30-day readmission multimodal risk prediction."""

    model_config = ConfigDict(extra="forbid")

    task: RiskTaskSelection = "both"
    include_clinical_note: bool = True
    patient: PatientClinicalInput


class EndpointRiskOutput(BaseModel):
    """Predictions for one risk endpoint (LightGBM, Bio_ClinicalBERT, Late-Fusion, Calibrated)."""

    endpoint: TaskEndpoint
    p_gbm: float = Field(ge=0.0, le=1.0)
    p_text: float | None = Field(default=None, ge=0.0, le=1.0)
    late_fusion_raw_prob: float = Field(ge=0.0, le=1.0)
    calibrated_probability: float = Field(ge=0.0, le=1.0)
    calibration_method: str
    calibration_status: str
    missing_note_fallback_used: bool
    missing_information_warnings: list[str]
    is_synthetic: bool
    data_source: str
    model_version: str = "6.1.0"
    preprocessing_version: str = "5C.1.0"
    feature_schema_hash: str | None = None
    confidence_level: str = "experimental_small_cohort"
    uncertainty_note: str = ""
    model_limitations: list[str] = Field(default_factory=list)
    late_fusion_explanation: dict[str, Any] | None = None


class RiskPredictionResponse(BaseModel):
    """Response from /api/v1/risk endpoints."""

    assessment_id: str | None = None
    generated_at_utc: datetime
    predictions: dict[str, EndpointRiskOutput]
    is_synthetic: bool
    clinical_notice: str


class MedicationRecommendRequest(BaseModel):
    """Request for unseen-patient GraphSAGE+BPR ranking + deterministic safety screening."""

    model_config = ConfigDict(extra="forbid")

    patient: PatientClinicalInput
    top_k: int = Field(default=5, ge=1, le=20)
    rule_source_mode: SafetyRuleSourceMode = "auto"


class SafetyScreenCandidateInput(BaseModel):
    """Direct deterministic safety screening check for one or more candidate ingredients."""

    model_config = ConfigDict(extra="forbid")

    candidate_ingredient_ids: list[int] = Field(min_length=1, max_length=20)
    patient: PatientClinicalInput
    rule_source_mode: SafetyRuleSourceMode = "auto"


class ScreenedCandidateResult(BaseModel):
    """Deterministic safety verdict and ranking details for a single ingredient candidate."""

    candidate_ingredient_id: int | None
    candidate_ingredient_name: str | None
    candidate_rank: int
    model_score: float | None
    ddi_status: Literal["flagged", "unresolved", "not_found"]
    contraindication_status: Literal["flagged", "unresolved", "not_found"]
    allergy_status: Literal["flagged", "unresolved", "not_found"] = "not_found"
    severity: str | None
    rule_identifiers: list[str]
    interacting_ingredients: list[str]
    explanation: list[str]
    ddi_disclaimer: str | None
    missing_clinical_information: list[str]
    final_eligibility_decision: Literal[
        "eligible", "flagged_excluded_severe", "flagged_caution", "unresolved"
    ]
    is_eligible: bool
    rule_source: str
    rule_source_versions: list[str] = Field(default_factory=list)
    is_synthetic_rules: bool
    ddi_details: list[dict[str, Any]] = Field(default_factory=list)
    contraindication_details: list[dict[str, Any]] = Field(default_factory=list)
    allergy_details: list[dict[str, Any]] = Field(default_factory=list)
    patient_specific_safety_factors: list[str] = Field(default_factory=list)
    ranking_evidence_available: bool = False
    explanation_status: str | None = None
    ranking_explanation: str | None = None
    recommendation_reasons: list[str] = Field(default_factory=list)
    supporting_graph_relationships: list[dict[str, str]] = Field(default_factory=list)
    safety_explanation_summary: str | None = None
    clinician_review_status: str | None = None


class MedicationRecommendationResponse(BaseModel):
    """Separated eligible, flagged, and unresolved medication candidates for clinician review."""

    assessment_id: str | None = None
    output_label: Literal["Medication Candidates (For Clinician Review)"]
    generated_at_utc: datetime
    inductive_retraining_required: bool
    top_k_considered: int
    eligible_candidates: list[ScreenedCandidateResult]
    flagged_candidates: list[ScreenedCandidateResult]
    unresolved_candidates: list[ScreenedCandidateResult]
    safety_rule_source: str
    is_synthetic: bool
    is_synthetic_rules: bool
    missing_information_warnings: list[str]
    clinical_notice: str
    clinician_review_summary: dict[str, Any] = Field(default_factory=dict)


class SafetyScreenResponse(BaseModel):
    """Response from deterministic safety-only screening endpoint."""

    screened_at_utc: datetime
    safety_rule_source: str
    is_synthetic_rules: bool
    safety_db_rule_count: int
    eligible_candidates: list[ScreenedCandidateResult]
    flagged_candidates: list[ScreenedCandidateResult]
    unresolved_candidates: list[ScreenedCandidateResult]
    clinical_notice: str
    clinician_review_summary: dict[str, Any] = Field(default_factory=dict)


class ShapExplainRequest(BaseModel):
    """Request for LightGBM SHAP explanation."""

    model_config = ConfigDict(extra="forbid")

    task: TaskEndpoint = "mortality"
    top_k_features: int = Field(default=10, ge=1, le=30)
    patient: PatientClinicalInput


class IgExplainRequest(BaseModel):
    """Request for Bio_ClinicalBERT Integrated Gradients explanation."""

    model_config = ConfigDict(extra="forbid")

    task: TaskEndpoint = "mortality"
    n_steps: int = Field(default=10, ge=2, le=32)
    top_k_tokens: int = Field(default=15, ge=1, le=30)
    patient: PatientClinicalInput


class GnnExplainRequest(BaseModel):
    """Request for Branch B GraphSAGE+BPR explanation on a candidate ingredient."""

    model_config = ConfigDict(extra="forbid")

    target_ingredient_id: int = Field(ge=1)
    epochs: int = Field(default=30, ge=5, le=100)
    top_k_edges: int = Field(default=8, ge=1, le=20)
    rule_source_mode: SafetyRuleSourceMode = "auto"
    patient: PatientClinicalInput


class UnifiedExplainRequest(BaseModel):
    """Request for separated Branch A + Branch B patient-level XAI explanations."""

    model_config = ConfigDict(extra="forbid")

    risk_task: RiskTaskSelection = "both"
    top_k_medications: int = Field(default=5, ge=1, le=20)
    shap_top_k: int = Field(default=10, ge=1, le=30)
    ig_n_steps: int = Field(default=8, ge=2, le=24)
    gnn_epochs: int = Field(default=25, ge=5, le=80)
    rule_source_mode: SafetyRuleSourceMode = "auto"
    patient: PatientClinicalInput


class UnifiedCdssResponse(BaseModel):
    """Unified Clinical Decision Support response combining Risk, Meds, Safety, and XAI."""

    assessment_id: str | None = None
    output_label: Literal["Medication Candidates (For Clinician Review)"]
    generated_at_utc: datetime
    decision_support_disclaimer: str
    is_synthetic: bool
    is_synthetic_rules: bool
    risk_assessment: dict[str, EndpointRiskOutput]
    medication_candidates: dict[str, Any]
    risk_prediction_explanations: dict[str, Any]
    medication_ranking_explanations: dict[str, Any]
    missing_information_warnings: list[str]
    unified_narrative_summary: dict[str, Any] = Field(default_factory=dict)


class ModelStatusResponse(BaseModel):
    """Diagnostic status of cached ML models and artifacts."""

    loaded_at_utc: datetime
    artifacts_dir: str
    is_synthetic: bool
    branch_a: dict[str, Any]
    branch_b: dict[str, Any]


RiskReviewStatus = Literal[
    "Pending Review",
    "Reviewed",
    "Requires Further Assessment",
]

MedicationCandidateDecision = Literal[
    "Pending",
    "Accepted for Further Consideration",
    "Rejected",
    "Requires Further Investigation",
]


class MedicationCandidateReviewItem(BaseModel):
    """Clinician review decision and rationale for a single medication candidate."""

    model_config = ConfigDict(extra="forbid")

    candidate_ingredient_id: int | None = None
    candidate_ingredient_name: str = Field(min_length=1, max_length=255)
    candidate_rank: int | None = Field(default=None, ge=1)
    decision: MedicationCandidateDecision = "Pending"
    reason_comment: str = Field(default="", max_length=2000)


class ClinicianReviewCreate(BaseModel):
    """Payload to save a new clinician review tied to a patient and assessment."""

    model_config = ConfigDict(extra="forbid")

    patient_identifier: str = Field(min_length=1, max_length=128)
    subject_id: int | None = Field(default=None, ge=1)
    assessment_identifier: str = Field(min_length=1, max_length=128)
    risk_review_status: RiskReviewStatus = "Pending Review"
    medication_reviews: list[MedicationCandidateReviewItem] = Field(default_factory=list)
    clinical_review_notes: str = Field(default="", max_length=8000)
    review_status: str = Field(default="Pending Review", min_length=1, max_length=64)
    is_synthetic_context: bool = True


class ClinicianReviewUpdate(BaseModel):
    """Payload to update an existing persisted clinician review."""

    model_config = ConfigDict(extra="forbid")

    risk_review_status: RiskReviewStatus | None = None
    medication_reviews: list[MedicationCandidateReviewItem] | None = None
    clinical_review_notes: str | None = Field(default=None, max_length=8000)
    review_status: str | None = Field(default=None, min_length=1, max_length=64)


class ClinicianReviewRead(BaseModel):
    """Persisted clinician review audit record."""

    review_id: int
    patient_identifier: str
    subject_id: int | None = None
    assessment_identifier: str
    clinician_user_id: int
    clinician_username: str
    clinician_full_name: str
    clinician_role: str
    risk_review_status: RiskReviewStatus
    medication_reviews: list[MedicationCandidateReviewItem]
    clinical_review_notes: str
    review_status: str
    is_synthetic_context: bool
    non_prescribing_notice: str
    created_at: datetime
    updated_at: datetime


class ClinicianReviewListResponse(BaseModel):
    """List response for persisted clinician reviews."""

    items: list[ClinicianReviewRead]
    total: int
