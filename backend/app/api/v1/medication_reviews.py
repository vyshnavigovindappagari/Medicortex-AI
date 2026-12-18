"""Phase 17 Clinician-Only Medication Review & Immutable Decision Audit API routes."""

from datetime import datetime

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.user import User
from ...schemas.medication_intelligence import (
    DecisionStatusType,
    MedicationCandidateDecisionRead,
    MedicationDecisionCreate,
    MedicationDecisionHistoryResponse,
)
from ...services import medication_review_decision_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated, require_clinician_only

router = APIRouter(
    prefix="/medication-reviews",
    tags=["Clinician Medication Decisions & Audit Trail (Phase 17)"],
)


@router.post(
    "/{candidate_id}/decision",
    response_model=MedicationCandidateDecisionRead,
    status_code=status.HTTP_201_CREATED,
    summary="Submit clinician decision (Approve / Reject / More Info) for a candidate",
)
def submit_medication_decision(
    candidate_id: int,
    payload: MedicationDecisionCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_clinician_only),
    registry: ModelRegistry = Depends(get_model_registry),
) -> MedicationCandidateDecisionRead:
    """Append an immutable clinician medication review decision (Clinician role strictly)."""
    return medication_review_decision_service.submit_clinician_medication_decision(
        db,
        candidate_id,
        payload,
        current_user=current_user,
        registry=registry,
    )


@router.get(
    "/history",
    response_model=MedicationDecisionHistoryResponse,
    summary="List complete traceable clinician medication decision history",
)
def get_medication_decision_history(
    patient_reference: str | None = Query(default=None),
    clinician_id: int | None = Query(default=None, ge=1),
    decision_status: DecisionStatusType | None = Query(default=None),
    candidate_id: int | None = Query(default=None, ge=1),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> MedicationDecisionHistoryResponse:
    """Retrieve immutable clinician medication decision audit records with filters."""
    return medication_review_decision_service.list_medication_decision_history(
        db,
        patient_reference=patient_reference,
        clinician_id=clinician_id,
        decision_status=decision_status,
        candidate_id=candidate_id,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )
