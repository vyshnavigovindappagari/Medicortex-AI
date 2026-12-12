"""Service layer for ehr.admissions CRUD and adult-age/temporal validation."""

from datetime import date, datetime

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models.ehr import Admission, Patient
from ..schemas.admission import AdmissionCreate, AdmissionUpdate
from .exceptions import ConflictError, DomainValidationError, NotFoundError


def _age_at_admission(dob: date, admittime: datetime) -> int:
    """Compute completed years of age at admission time."""
    admit_date = admittime.date()
    return (
        admit_date.year
        - dob.year
        - ((admit_date.month, admit_date.day) < (dob.month, dob.day))
    )


def list_admissions(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    subject_id: int | None = None,
) -> tuple[list[Admission], int]:
    """Return paginated admissions optionally filtered by patient subject_id."""
    stmt = select(Admission)
    count_stmt = select(func.count()).select_from(Admission)
    if subject_id is not None:
        stmt = stmt.where(Admission.subject_id == subject_id)
        count_stmt = count_stmt.where(Admission.subject_id == subject_id)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(Admission.hadm_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_admission(db: Session, hadm_id: int) -> Admission:
    """Retrieve an admission by hadm_id or raise NotFoundError."""
    admission = db.get(Admission, hadm_id)
    if admission is None:
        raise NotFoundError(f"Admission {hadm_id} not found.")
    return admission


def create_admission(db: Session, payload: AdmissionCreate) -> Admission:
    """Create a hospital admission after validating parent patient and adult age (>= 18)."""
    patient = db.get(Patient, payload.subject_id)
    if patient is None:
        raise NotFoundError(f"Patient {payload.subject_id} not found.")

    if _age_at_admission(patient.dob, payload.admittime) < 18:
        raise DomainValidationError(
            "Admissions must meet the adult cohort requirement (age >= 18 at admission)."
        )

    admission = Admission(
        subject_id=payload.subject_id,
        admittime=payload.admittime,
        dischtime=payload.dischtime,
        deathtime=payload.deathtime,
        mortality_index_time=payload.mortality_index_time,
        mortality_label=payload.mortality_label,
        readmission_30d_label=payload.readmission_30d_label,
        competing_death_flag=payload.competing_death_flag,
    )
    db.add(admission)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Unable to create admission due to a constraint error.") from exc
    db.refresh(admission)
    return admission


def update_admission(db: Session, hadm_id: int, payload: AdmissionUpdate) -> Admission:
    """Update an admission while enforcing temporal ordering invariants."""
    admission = get_admission(db, hadm_id)

    new_disch = (
        payload.dischtime if "dischtime" in payload.model_fields_set else admission.dischtime
    )
    new_death = (
        payload.deathtime if "deathtime" in payload.model_fields_set else admission.deathtime
    )
    new_index = (
        payload.mortality_index_time
        if payload.mortality_index_time is not None
        else admission.mortality_index_time
    )

    if new_disch is not None and new_disch < admission.admittime:
        raise DomainValidationError("dischtime cannot precede admittime.")
    if new_death is not None and new_death < admission.admittime:
        raise DomainValidationError("deathtime cannot precede admittime.")
    if new_index < admission.admittime:
        raise DomainValidationError("mortality_index_time cannot precede admittime.")

    if "dischtime" in payload.model_fields_set:
        admission.dischtime = payload.dischtime
    if "deathtime" in payload.model_fields_set:
        admission.deathtime = payload.deathtime
    if payload.mortality_index_time is not None:
        admission.mortality_index_time = payload.mortality_index_time
    if "mortality_label" in payload.model_fields_set:
        admission.mortality_label = payload.mortality_label
    if "readmission_30d_label" in payload.model_fields_set:
        admission.readmission_30d_label = payload.readmission_30d_label
    if payload.competing_death_flag is not None:
        admission.competing_death_flag = payload.competing_death_flag

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Unable to update admission due to a constraint error.") from exc
    db.refresh(admission)
    return admission


def delete_admission(db: Session, hadm_id: int) -> None:
    """Delete an admission encounter."""
    admission = get_admission(db, hadm_id)
    db.delete(admission)
    db.commit()
