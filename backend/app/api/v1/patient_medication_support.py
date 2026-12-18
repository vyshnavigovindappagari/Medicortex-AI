"""Patient-centric, assessment-scoped Medication Decision Support API routes."""

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.medication_intelligence import (
    MedicationCandidateDecisionRead,
    PatientMedicationAssessmentRead,
    PatientMedicationAssessmentSummary,
    PatientMedicationSupportRequest,
    PatientScopedDecisionRequest,
)
from ...services import patient_medication_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated, require_clinician_only

router = APIRouter(
    prefix="/patient-medication-support",
    tags=["Patient-Centric Medication Support"],
)


@router.post(
    "/assessments",
    response_model=PatientMedicationAssessmentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Generate patient- and assessment-scoped medication candidates",
)
def create_patient_medication_assessment(
    payload: PatientMedicationSupportRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("patient_med_assess", max_requests=60, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> PatientMedicationAssessmentRead:
    """Evaluate validated clinical context and store only patient-relevant candidates."""
    return patient_medication_service.generate_patient_medication_assessment(
        db,
        payload,
        current_user=current_user,
        registry=registry,
    )


@router.get(
    "/assessments/{assessment_id}",
    response_model=PatientMedicationAssessmentRead,
    summary="Retrieve a patient-scoped medication assessment verifying patient ownership",
)
def get_patient_medication_assessment(
    assessment_id: int,
    patient_key: str = Query(min_length=1, max_length=128),
    subject_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PatientMedicationAssessmentRead:
    """Return assessment and candidate set strictly if owned by the requested patient."""
    return patient_medication_service.get_patient_medication_assessment(
        db,
        assessment_id,
        patient_key=patient_key,
        subject_id=subject_id,
    )


@router.get(
    "/patients/{patient_key}/assessments",
    response_model=list[PatientMedicationAssessmentSummary],
    summary="List historical medication support assessments for one validated patient",
)
def list_patient_assessments(
    patient_key: str,
    subject_id: int | None = Query(default=None, ge=1),
    limit: int = Query(default=20, ge=1, le=50),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> list[PatientMedicationAssessmentSummary]:
    """List persisted medication assessments scoped strictly to one patient."""
    return patient_medication_service.list_patient_medication_assessments(
        db,
        patient_key=patient_key,
        subject_id=subject_id,
        limit=limit,
    )


@router.post(
    "/candidates/{patient_candidate_id}/decision",
    response_model=MedicationCandidateDecisionRead,
    status_code=status.HTTP_201_CREATED,
    summary="Submit clinician decision for a patient-scoped candidate (Clinician only)",
)
def submit_patient_candidate_decision(
    patient_candidate_id: int,
    payload: PatientScopedDecisionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_clinician_only),
) -> MedicationCandidateDecisionRead:
    """Append an immutable clinician medication review decision scoped to patient & assessment."""
    return patient_medication_service.submit_patient_scoped_decision(
        db,
        patient_candidate_id,
        payload,
        current_user=current_user,
    )
