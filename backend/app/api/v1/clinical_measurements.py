"""API endpoints for ehr.clinical_measurements."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.ehr import ClinicalMeasurement
from ...models.user import User
from ...schemas.clinical_measurement import (
    ClinicalMeasurementCreate,
    ClinicalMeasurementRead,
    ClinicalMeasurementUpdate,
)
from ...schemas.common import PaginatedResponse
from ...services import clinical_record_service
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/clinical-measurements", tags=["Clinical Measurements"])


@router.get(
    "",
    response_model=PaginatedResponse[ClinicalMeasurementRead],
    summary="List clinical measurements",
)
def list_measurements(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    hadm_id: int | None = Query(default=None),
    category: str | None = Query(default=None),
    pre_index_only: bool = Query(default=False),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[ClinicalMeasurementRead]:
    """List vitals/lab measurements with optional pre-index temporal filtering."""
    items, total = clinical_record_service.list_measurements(
        db,
        limit=limit,
        offset=offset,
        hadm_id=hadm_id,
        category=category,
        pre_index_only=pre_index_only,
    )
    return PaginatedResponse[ClinicalMeasurementRead](
        items=[ClinicalMeasurementRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{measurement_id}",
    response_model=ClinicalMeasurementRead,
    summary="Get clinical measurement by ID",
)
def get_measurement(
    measurement_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> ClinicalMeasurement:
    """Retrieve a single clinical measurement."""
    return clinical_record_service.get_measurement(db, measurement_id)


@router.post(
    "",
    response_model=ClinicalMeasurementRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a clinical measurement (Admin / Clinician)",
)
def create_measurement(
    payload: ClinicalMeasurementCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> ClinicalMeasurement:
    """Create a clinical measurement after validating the admission."""
    return clinical_record_service.create_measurement(db, payload)


@router.patch(
    "/{measurement_id}",
    response_model=ClinicalMeasurementRead,
    summary="Update a clinical measurement (Admin / Clinician)",
)
def update_measurement(
    measurement_id: int,
    payload: ClinicalMeasurementUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> ClinicalMeasurement:
    """Update a clinical measurement."""
    return clinical_record_service.update_measurement(db, measurement_id, payload)


@router.delete(
    "/{measurement_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a clinical measurement (Admin / Clinician)",
)
def delete_measurement(
    measurement_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Response:
    """Delete a clinical measurement."""
    clinical_record_service.delete_measurement(db, measurement_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
