"""API endpoints for ehr.admissions."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.ehr import Admission
from ...models.user import User
from ...schemas.admission import AdmissionCreate, AdmissionRead, AdmissionUpdate
from ...schemas.common import PaginatedResponse
from ...services import admission_service
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/admissions", tags=["Admissions"])


@router.get(
    "",
    response_model=PaginatedResponse[AdmissionRead],
    summary="List hospital admissions",
)
def list_admissions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    subject_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[AdmissionRead]:
    """List admissions with pagination and optional subject_id filter."""
    items, total = admission_service.list_admissions(
        db, limit=limit, offset=offset, subject_id=subject_id
    )
    return PaginatedResponse[AdmissionRead](
        items=[AdmissionRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{hadm_id}",
    response_model=AdmissionRead,
    summary="Get admission by hadm_id",
)
def get_admission(
    hadm_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> Admission:
    """Retrieve a single hospital admission."""
    return admission_service.get_admission(db, hadm_id)


@router.post(
    "",
    response_model=AdmissionRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create an adult hospital admission (Admin / Clinician)",
)
def create_admission(
    payload: AdmissionCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Admission:
    """Create a hospital admission after validating patient and adult age (>= 18)."""
    return admission_service.create_admission(db, payload)


@router.patch(
    "/{hadm_id}",
    response_model=AdmissionRead,
    summary="Update a hospital admission (Admin / Clinician)",
)
def update_admission(
    hadm_id: int,
    payload: AdmissionUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Admission:
    """Update an admission encounter."""
    return admission_service.update_admission(db, hadm_id, payload)


@router.delete(
    "/{hadm_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a hospital admission (Admin / Clinician)",
)
def delete_admission(
    hadm_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Response:
    """Delete an admission encounter."""
    admission_service.delete_admission(db, hadm_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
