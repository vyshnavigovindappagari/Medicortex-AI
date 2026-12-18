"""Service layer for persistent, auditable Clinician Reviews in PostgreSQL."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models.clinician_review import ClinicianReview
from ..models.ehr import Patient
from ..models.user import User
from ..schemas.clinical_support import (
    ClinicianReviewCreate,
    ClinicianReviewListResponse,
    ClinicianReviewRead,
    ClinicianReviewUpdate,
    MedicationCandidateReviewItem,
)
from .exceptions import ConflictError, DomainValidationError, NotFoundError

NON_PRESCRIBING_REVIEW_NOTICE = (
    "This system supports clinical decision-making and does not replace professional "
    "clinical judgment. Review acceptance is never an automatic prescription, medication "
    "order, or treatment authorization."
)


def _to_read_schema(row: ClinicianReview) -> ClinicianReviewRead:
    med_items = [
        MedicationCandidateReviewItem.model_validate(item)
        for item in (row.medication_reviews_json or [])
    ]
    return ClinicianReviewRead(
        review_id=row.review_id,
        patient_identifier=row.patient_identifier,
        subject_id=row.subject_id,
        assessment_identifier=row.assessment_identifier,
        clinician_user_id=row.clinician_user_id,
        clinician_username=row.clinician_username,
        clinician_full_name=row.clinician_full_name,
        clinician_role=row.clinician_role,
        risk_review_status=row.risk_review_status,  # type: ignore[arg-type]
        medication_reviews=med_items,
        clinical_review_notes=row.clinical_review_notes,
        review_status=row.review_status,
        is_synthetic_context=bool(row.is_synthetic_context),
        non_prescribing_notice=NON_PRESCRIBING_REVIEW_NOTICE,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def create_clinician_review(
    db: Session,
    payload: ClinicianReviewCreate,
    *,
    current_user: User,
) -> ClinicianReviewRead:
    """Create a new persistent clinician review attributed strictly to the signed-in user."""
    if payload.subject_id is not None:
        if db.get(Patient, payload.subject_id) is None:
            raise DomainValidationError(
                f"Referenced patient subject_id={payload.subject_id} was not found."
            )

    existing = db.execute(
        select(ClinicianReview).where(
            ClinicianReview.patient_identifier == payload.patient_identifier.strip(),
            ClinicianReview.assessment_identifier == payload.assessment_identifier.strip(),
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(
            "A clinician review already exists for this patient and assessment; use update instead."
        )

    row = ClinicianReview(
        patient_identifier=payload.patient_identifier.strip(),
        subject_id=payload.subject_id,
        assessment_identifier=payload.assessment_identifier.strip(),
        clinician_user_id=current_user.user_id,
        clinician_username=current_user.username,
        clinician_full_name=current_user.full_name,
        clinician_role=current_user.role,
        risk_review_status=payload.risk_review_status,
        medication_reviews_json=[item.model_dump() for item in payload.medication_reviews],
        clinical_review_notes=payload.clinical_review_notes,
        review_status=payload.review_status.strip(),
        is_synthetic_context=payload.is_synthetic_context,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Duplicate review for patient and assessment.") from exc
    db.refresh(row)
    return _to_read_schema(row)


def update_clinician_review(
    db: Session,
    review_id: int,
    payload: ClinicianReviewUpdate,
    *,
    current_user: User,
) -> ClinicianReviewRead:
    """Update an existing clinician review and record the latest authenticated reviewer."""
    row = db.get(ClinicianReview, review_id)
    if row is None:
        raise NotFoundError(f"Clinician review #{review_id} was not found.")

    if payload.risk_review_status is not None:
        row.risk_review_status = payload.risk_review_status
    if payload.medication_reviews is not None:
        row.medication_reviews_json = [item.model_dump() for item in payload.medication_reviews]
    if payload.clinical_review_notes is not None:
        row.clinical_review_notes = payload.clinical_review_notes
    if payload.review_status is not None:
        row.review_status = payload.review_status.strip()

    row.clinician_user_id = current_user.user_id
    row.clinician_username = current_user.username
    row.clinician_full_name = current_user.full_name
    row.clinician_role = current_user.role

    db.commit()
    db.refresh(row)
    return _to_read_schema(row)


def get_review_by_assessment(
    db: Session,
    assessment_identifier: str,
    *,
    patient_identifier: str | None = None,
) -> ClinicianReviewRead:
    """Retrieve a persisted review by assessment identifier (and optional patient identifier)."""
    stmt = select(ClinicianReview).where(
        ClinicianReview.assessment_identifier == assessment_identifier.strip()
    )
    if patient_identifier is not None and patient_identifier.strip():
        stmt = stmt.where(ClinicianReview.patient_identifier == patient_identifier.strip())
    stmt = stmt.order_by(ClinicianReview.updated_at.desc())
    row = db.execute(stmt).scalars().first()
    if row is None:
        raise NotFoundError(
            f"No clinician review found for assessment '{assessment_identifier}'."
        )
    return _to_read_schema(row)


def list_clinician_reviews(
    db: Session,
    *,
    patient_identifier: str | None = None,
    assessment_identifier: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> ClinicianReviewListResponse:
    """List persisted clinician reviews with optional patient/assessment filtering."""
    filters = []
    if patient_identifier:
        filters.append(ClinicianReview.patient_identifier == patient_identifier.strip())
    if assessment_identifier:
        filters.append(ClinicianReview.assessment_identifier == assessment_identifier.strip())

    count_stmt = select(func.count()).select_from(ClinicianReview)
    data_stmt = select(ClinicianReview)
    if filters:
        count_stmt = count_stmt.where(*filters)
        data_stmt = data_stmt.where(*filters)

    total = int(db.execute(count_stmt).scalar_one())
    rows = (
        db.execute(
            data_stmt.order_by(ClinicianReview.updated_at.desc()).limit(limit).offset(offset)
        )
        .scalars()
        .all()
    )
    return ClinicianReviewListResponse(
        items=[_to_read_schema(r) for r in rows],
        total=total,
    )
