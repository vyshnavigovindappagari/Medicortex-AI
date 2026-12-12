"""API endpoints for ehr.diagnoses."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.ehr import Diagnosis
from ...models.user import User
from ...schemas.common import PaginatedResponse
from ...schemas.diagnosis import DiagnosisCreate, DiagnosisRead, DiagnosisUpdate
from ...services import clinical_record_service
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/diagnoses", tags=["Diagnoses"])


@router.get(
    "",
    response_model=PaginatedResponse[DiagnosisRead],
    summary="List diagnoses",
)
def list_diagnoses(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    hadm_id: int | None = Query(default=None),
    exclude_billing_codes: bool = Query(default=False),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[DiagnosisRead]:
    """List ICD-9 diagnoses with optional billing-code exclusion."""
    items, total = clinical_record_service.list_diagnoses(
        db,
        limit=limit,
        offset=offset,
        hadm_id=hadm_id,
        exclude_billing_codes=exclude_billing_codes,
    )
    return PaginatedResponse[DiagnosisRead](
        items=[DiagnosisRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{diag_id}",
    response_model=DiagnosisRead,
    summary="Get diagnosis by ID",
)
def get_diagnosis(
    diag_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> Diagnosis:
    """Retrieve a single diagnosis."""
    return clinical_record_service.get_diagnosis(db, diag_id)


@router.post(
    "",
    response_model=DiagnosisRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a diagnosis (Admin / Clinician)",
)
def create_diagnosis(
    payload: DiagnosisCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Diagnosis:
    """Create a diagnosis after validating the admission."""
    return clinical_record_service.create_diagnosis(db, payload)


@router.patch(
    "/{diag_id}",
    response_model=DiagnosisRead,
    summary="Update a diagnosis (Admin / Clinician)",
)
def update_diagnosis(
    diag_id: int,
    payload: DiagnosisUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Diagnosis:
    """Update a diagnosis record."""
    return clinical_record_service.update_diagnosis(db, diag_id, payload)


@router.delete(
    "/{diag_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a diagnosis (Admin / Clinician)",
)
def delete_diagnosis(
    diag_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Response:
    """Delete a diagnosis record."""
    clinical_record_service.delete_diagnosis(db, diag_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
