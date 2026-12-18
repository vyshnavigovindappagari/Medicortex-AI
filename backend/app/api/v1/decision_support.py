"""Unified Clinical Decision Support, Model Status & Clinician Review APIs."""

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import (
    ClinicianReviewCreate,
    ClinicianReviewListResponse,
    ClinicianReviewRead,
    ClinicianReviewUpdate,
    ModelStatusResponse,
    UnifiedCdssResponse,
    UnifiedExplainRequest,
)
from ...services import clinical_ml_service, clinician_review_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/decision-support", tags=["Unified Clinical Decision Support"])


@router.get(
    "/models/status",
    response_model=ModelStatusResponse,
    summary="Inspect loaded ML models and saved checkpoint readiness",
)
def get_models_status(
    _: User = Depends(require_authenticated),
    registry: ModelRegistry = Depends(get_model_registry),
) -> ModelStatusResponse:
    """Return non-sensitive diagnostic status for Branch A, Branch B, and XAI artifacts."""
    return ModelStatusResponse(**registry.status())


@router.post(
    "/assess",
    response_model=UnifiedCdssResponse,
    summary="Unified clinical risk, medication candidate, safety, and XAI assessment",
)
def assess_patient_cdss(
    payload: UnifiedExplainRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("cdss_assess", max_requests=15, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> UnifiedCdssResponse:
    """Combine Branch A risk assessment, Branch B Medication Candidates, SafetyScreener, and XAI."""
    return clinical_ml_service.unified_clinical_decision_support(
        payload.patient,
        risk_task=payload.risk_task,
        top_k_medications=payload.top_k_medications,
        shap_top_k=payload.shap_top_k,
        ig_n_steps=payload.ig_n_steps,
        gnn_epochs=payload.gnn_epochs,
        rule_source_mode=payload.rule_source_mode,
        db=db,
        registry=registry,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )


@router.get(
    "/reviews",
    response_model=ClinicianReviewListResponse,
    summary="List persisted clinician reviews",
)
def list_reviews(
    patient_identifier: str | None = Query(default=None),
    assessment_identifier: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> ClinicianReviewListResponse:
    """List auditable clinician reviews filtered by patient or assessment identifier."""
    return clinician_review_service.list_clinician_reviews(
        db,
        patient_identifier=patient_identifier,
        assessment_identifier=assessment_identifier,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/reviews/by-assessment/{assessment_identifier}",
    response_model=ClinicianReviewRead,
    summary="Retrieve clinician review associated with an assessment",
)
def get_review_for_assessment(
    assessment_identifier: str,
    patient_identifier: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> ClinicianReviewRead:
    """Retrieve a persisted clinician review for the specified assessment."""
    return clinician_review_service.get_review_by_assessment(
        db,
        assessment_identifier,
        patient_identifier=patient_identifier,
    )


@router.post(
    "/reviews",
    response_model=ClinicianReviewRead,
    status_code=status.HTTP_201_CREATED,
    summary="Save a new clinician review (Clinician / Admin)",
)
def save_clinician_review(
    payload: ClinicianReviewCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_clinical_writer),
) -> ClinicianReviewRead:
    """Persist a clinician review associated with a patient and assessment."""
    return clinician_review_service.create_clinician_review(
        db, payload, current_user=current_user
    )


@router.patch(
    "/reviews/{review_id}",
    response_model=ClinicianReviewRead,
    summary="Update an existing clinician review (Clinician / Admin)",
)
@router.put(
    "/reviews/{review_id}",
    response_model=ClinicianReviewRead,
    include_in_schema=False,
)
def update_clinician_review(
    review_id: int,
    payload: ClinicianReviewUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_clinical_writer),
) -> ClinicianReviewRead:
    """Update an existing persisted clinician review with clinician audit attribution."""
    return clinician_review_service.update_clinician_review(
        db, review_id, payload, current_user=current_user
    )
