"""API endpoints for ehr.clinical_notes."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.ehr import ClinicalNote
from ...models.user import User
from ...schemas.clinical_note import (
    ClinicalNoteCreate,
    ClinicalNoteRead,
    ClinicalNoteUpdate,
)
from ...schemas.common import PaginatedResponse
from ...services import clinical_record_service
from ..deps import require_authenticated, require_clinical_writer

router = APIRouter(prefix="/clinical-notes", tags=["Clinical Notes"])


@router.get(
    "",
    response_model=PaginatedResponse[ClinicalNoteRead],
    summary="List clinical notes",
)
def list_notes(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    hadm_id: int | None = Query(default=None),
    pre_index_only: bool = Query(default=False),
    exclude_discharge_summaries: bool = Query(default=False),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[ClinicalNoteRead]:
    """List clinical notes with optional pre-index and discharge-summary exclusion."""
    items, total = clinical_record_service.list_notes(
        db,
        limit=limit,
        offset=offset,
        hadm_id=hadm_id,
        pre_index_only=pre_index_only,
        exclude_discharge_summaries=exclude_discharge_summaries,
    )
    return PaginatedResponse[ClinicalNoteRead](
        items=[ClinicalNoteRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{note_id}",
    response_model=ClinicalNoteRead,
    summary="Get clinical note by ID",
)
def get_note(
    note_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> ClinicalNote:
    """Retrieve a single clinical note."""
    return clinical_record_service.get_note(db, note_id)


@router.post(
    "",
    response_model=ClinicalNoteRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a clinical note (Admin / Clinician)",
)
def create_note(
    payload: ClinicalNoteCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> ClinicalNote:
    """Create a clinical note after validating the admission."""
    return clinical_record_service.create_note(db, payload)


@router.patch(
    "/{note_id}",
    response_model=ClinicalNoteRead,
    summary="Update a clinical note (Admin / Clinician)",
)
def update_note(
    note_id: int,
    payload: ClinicalNoteUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> ClinicalNote:
    """Update a clinical note."""
    return clinical_record_service.update_note(db, note_id, payload)


@router.delete(
    "/{note_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a clinical note (Admin / Clinician)",
)
def delete_note(
    note_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_clinical_writer),
) -> Response:
    """Delete a clinical note."""
    clinical_record_service.delete_note(db, note_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
