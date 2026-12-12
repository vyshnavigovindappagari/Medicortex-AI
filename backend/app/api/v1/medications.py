"""API endpoints for ehr.medications."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.ehr import Medication
from ...models.user import User
from ...schemas.common import PaginatedResponse
from ...schemas.medication import MedicationCreate, MedicationRead, MedicationUpdate
from ...services import clinical_record_service
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/medications", tags=["Medications"])


@router.get(
    "",
    response_model=PaginatedResponse[MedicationRead],
    summary="List medication prescriptions",
)
def list_medications(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    hadm_id: int | None = Query(default=None),
    is_historical: bool | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[MedicationRead]:
    """List medications with optional admission and historical filters."""
    items, total = clinical_record_service.list_medications(
        db,
        limit=limit,
        offset=offset,
        hadm_id=hadm_id,
        is_historical=is_historical,
    )
    return PaginatedResponse[MedicationRead](
        items=[MedicationRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{med_id}",
    response_model=MedicationRead,
    summary="Get medication by ID",
)
def get_medication(
    med_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> Medication:
    """Retrieve a single medication prescription."""
    return clinical_record_service.get_medication(db, med_id)


@router.post(
    "",
    response_model=MedicationRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a medication prescription (Admin / Clinician)",
)
def create_medication(
    payload: MedicationCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Medication:
    """Create a medication after validating admission and optional ingredient_id."""
    return clinical_record_service.create_medication(db, payload)


@router.patch(
    "/{med_id}",
    response_model=MedicationRead,
    summary="Update a medication prescription (Admin / Clinician)",
)
def update_medication(
    med_id: int,
    payload: MedicationUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Medication:
    """Update a medication prescription."""
    return clinical_record_service.update_medication(db, med_id, payload)


@router.delete(
    "/{med_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a medication prescription (Admin / Clinician)",
)
def delete_medication(
    med_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Response:
    """Delete a medication prescription."""
    clinical_record_service.delete_medication(db, med_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
