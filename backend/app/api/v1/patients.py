"""API endpoints for ehr.patients."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.ehr import Patient
from ...models.user import User
from ...schemas.common import PaginatedResponse
from ...schemas.patient import (
    PatientClinicalContextRead,
    PatientCreate,
    PatientRead,
    PatientUpdate,
    SplitGroup,
)
from ...services import patient_service
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/patients", tags=["Patients"])


@router.get(
    "",
    response_model=PaginatedResponse[PatientRead],
    summary="List patients",
)
def list_patients(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    split_group: SplitGroup | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[PatientRead]:
    """List patients with pagination and optional split_group filter."""
    items, total = patient_service.list_patients(
        db, limit=limit, offset=offset, split_group=split_group
    )
    return PaginatedResponse[PatientRead](
        items=[PatientRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{subject_id}",
    response_model=PatientRead,
    summary="Get patient by subject_id",
)
def get_patient(
    subject_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> Patient:
    """Retrieve a single patient record."""
    return patient_service.get_patient(db, subject_id)


@router.get(
    "/{subject_id}/clinical-context",
    response_model=PatientClinicalContextRead,
    summary="Retrieve strictly patient-scoped pre-index clinical context for medication review",
)
def get_patient_clinical_context(
    subject_id: int,
    hadm_id: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PatientClinicalContextRead:
    """Load de-identified pre-index diagnoses, vitals/labs, meds, and availability for one patient."""
    return patient_service.get_patient_clinical_context(db, subject_id, hadm_id=hadm_id)


@router.post(
    "",
    response_model=PatientRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a patient record (Admin / Clinician)",
)
def create_patient(
    payload: PatientCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Patient:
    """Create a new patient record."""
    return patient_service.create_patient(db, payload)


@router.patch(
    "/{subject_id}",
    response_model=PatientRead,
    summary="Update a patient record (Admin / Clinician)",
)
def update_patient(
    subject_id: int,
    payload: PatientUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Patient:
    """Update a patient record."""
    return patient_service.update_patient(db, subject_id, payload)


@router.delete(
    "/{subject_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a patient record (Admin / Clinician)",
)
def delete_patient(
    subject_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Response:
    """Delete a patient record and cascading encounters."""
    patient_service.delete_patient(db, subject_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
