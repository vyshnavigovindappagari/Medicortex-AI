"""Service layer for ehr.patients CRUD and split-group queries."""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models.ehr import Patient
from ..schemas.patient import PatientCreate, PatientUpdate, SplitGroup
from .exceptions import ConflictError, DomainValidationError, NotFoundError


def list_patients(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    split_group: SplitGroup | None = None,
) -> tuple[list[Patient], int]:
    """Return paginated patients optionally filtered by 70/15/15 split group."""
    stmt = select(Patient)
    count_stmt = select(func.count()).select_from(Patient)
    if split_group is not None:
        stmt = stmt.where(Patient.split_group == split_group)
        count_stmt = count_stmt.where(Patient.split_group == split_group)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(Patient.subject_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_patient(db: Session, subject_id: int) -> Patient:
    """Retrieve a patient by subject_id or raise NotFoundError."""
    patient = db.get(Patient, subject_id)
    if patient is None:
        raise NotFoundError(f"Patient {subject_id} not found.")
    return patient


def create_patient(db: Session, payload: PatientCreate) -> Patient:
    """Create a new patient record."""
    patient = Patient(
        gender=payload.gender,
        dob=payload.dob,
        dod=payload.dod,
        split_group=payload.split_group,
    )
    db.add(patient)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Unable to create patient due to a constraint error.") from exc
    db.refresh(patient)
    return patient


def update_patient(db: Session, subject_id: int, payload: PatientUpdate) -> Patient:
    """Update a patient while preserving date consistency."""
    patient = get_patient(db, subject_id)

    new_dob = payload.dob if payload.dob is not None else patient.dob
    new_dod = payload.dod if "dod" in payload.model_fields_set else patient.dod
    if new_dod is not None and new_dod < new_dob:
        raise DomainValidationError("Date of death (dod) cannot precede date of birth (dob).")

    if payload.gender is not None:
        patient.gender = payload.gender
    if payload.dob is not None:
        patient.dob = payload.dob
    if "dod" in payload.model_fields_set:
        patient.dod = payload.dod
    if payload.split_group is not None:
        patient.split_group = payload.split_group

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Unable to update patient due to a constraint error.") from exc
    db.refresh(patient)
    return patient


def delete_patient(db: Session, subject_id: int) -> None:
    """Delete a patient record and cascading encounters."""
    patient = get_patient(db, subject_id)
    db.delete(patient)
    db.commit()
