"""Service layer for measurements, notes, diagnoses, and medications with leakage controls."""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models.ehr import (
    Admission,
    ClinicalMeasurement,
    ClinicalNote,
    Diagnosis,
    Medication,
)
from ..models.safety import DrugIngredient
from ..schemas.clinical_measurement import (
    ClinicalMeasurementCreate,
    ClinicalMeasurementUpdate,
)
from ..schemas.clinical_note import ClinicalNoteCreate, ClinicalNoteUpdate
from ..schemas.diagnosis import DiagnosisCreate, DiagnosisUpdate
from ..schemas.medication import MedicationCreate, MedicationUpdate
from .exceptions import ConflictError, DomainValidationError, NotFoundError


def _require_admission(db: Session, hadm_id: int) -> Admission:
    """Ensure parent admission exists before creating or filtering clinical records."""
    admission = db.get(Admission, hadm_id)
    if admission is None:
        raise NotFoundError(f"Admission {hadm_id} not found.")
    return admission


def _require_ingredient(db: Session, ingredient_id: int) -> DrugIngredient:
    """Ensure referenced canonical drug ingredient exists."""
    ingredient = db.get(DrugIngredient, ingredient_id)
    if ingredient is None:
        raise NotFoundError(f"DrugIngredient {ingredient_id} not found.")
    return ingredient


# --- Clinical Measurements ---


def list_measurements(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    hadm_id: int | None = None,
    category: str | None = None,
    pre_index_only: bool = False,
) -> tuple[list[ClinicalMeasurement], int]:
    """List clinical measurements with optional pre-index temporal cutoff."""
    stmt = select(ClinicalMeasurement)
    count_stmt = select(func.count()).select_from(ClinicalMeasurement)

    if pre_index_only:
        if hadm_id is None:
            raise DomainValidationError("hadm_id is required when pre_index_only=true.")
        admission = _require_admission(db, hadm_id)
        stmt = stmt.where(ClinicalMeasurement.charttime < admission.mortality_index_time)
        count_stmt = count_stmt.where(
            ClinicalMeasurement.charttime < admission.mortality_index_time
        )

    if hadm_id is not None:
        stmt = stmt.where(ClinicalMeasurement.hadm_id == hadm_id)
        count_stmt = count_stmt.where(ClinicalMeasurement.hadm_id == hadm_id)
    if category is not None:
        stmt = stmt.where(ClinicalMeasurement.category == category)
        count_stmt = count_stmt.where(ClinicalMeasurement.category == category)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(ClinicalMeasurement.measurement_id.asc())
            .limit(limit)
            .offset(offset)
        ).scalars()
    )
    return items, total


def get_measurement(db: Session, measurement_id: int) -> ClinicalMeasurement:
    """Retrieve a measurement by ID."""
    record = db.get(ClinicalMeasurement, measurement_id)
    if record is None:
        raise NotFoundError(f"ClinicalMeasurement {measurement_id} not found.")
    return record


def create_measurement(
    db: Session, payload: ClinicalMeasurementCreate
) -> ClinicalMeasurement:
    """Create a measurement after verifying parent admission exists."""
    _require_admission(db, payload.hadm_id)
    record = ClinicalMeasurement(
        hadm_id=payload.hadm_id,
        itemid=payload.itemid,
        category=payload.category,
        charttime=payload.charttime,
        valuenum=payload.valuenum,
        standardized_value=payload.standardized_value,
        unit=payload.unit,
        is_out_of_range=payload.is_out_of_range,
        is_missing_flag=payload.is_missing_flag,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_measurement(
    db: Session, measurement_id: int, payload: ClinicalMeasurementUpdate
) -> ClinicalMeasurement:
    """Update a clinical measurement."""
    record = get_measurement(db, measurement_id)
    for field in (
        "valuenum",
        "standardized_value",
        "unit",
        "is_out_of_range",
        "is_missing_flag",
    ):
        if field in payload.model_fields_set:
            setattr(record, field, getattr(payload, field))
    db.commit()
    db.refresh(record)
    return record


def delete_measurement(db: Session, measurement_id: int) -> None:
    """Delete a clinical measurement."""
    record = get_measurement(db, measurement_id)
    db.delete(record)
    db.commit()


# --- Clinical Notes ---


def list_notes(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    hadm_id: int | None = None,
    pre_index_only: bool = False,
    exclude_discharge_summaries: bool = False,
) -> tuple[list[ClinicalNote], int]:
    """List clinical notes with optional pre-index and discharge-summary filters."""
    stmt = select(ClinicalNote)
    count_stmt = select(func.count()).select_from(ClinicalNote)

    if pre_index_only:
        if hadm_id is None:
            raise DomainValidationError("hadm_id is required when pre_index_only=true.")
        admission = _require_admission(db, hadm_id)
        stmt = stmt.where(ClinicalNote.charttime < admission.mortality_index_time)
        count_stmt = count_stmt.where(
            ClinicalNote.charttime < admission.mortality_index_time
        )

    if hadm_id is not None:
        stmt = stmt.where(ClinicalNote.hadm_id == hadm_id)
        count_stmt = count_stmt.where(ClinicalNote.hadm_id == hadm_id)
    if exclude_discharge_summaries:
        stmt = stmt.where(ClinicalNote.is_discharge_summary.is_(False))
        count_stmt = count_stmt.where(ClinicalNote.is_discharge_summary.is_(False))

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(ClinicalNote.note_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_note(db: Session, note_id: int) -> ClinicalNote:
    """Retrieve a clinical note by ID."""
    record = db.get(ClinicalNote, note_id)
    if record is None:
        raise NotFoundError(f"ClinicalNote {note_id} not found.")
    return record


def create_note(db: Session, payload: ClinicalNoteCreate) -> ClinicalNote:
    """Create a clinical note after verifying parent admission exists."""
    _require_admission(db, payload.hadm_id)
    record = ClinicalNote(
        hadm_id=payload.hadm_id,
        category=payload.category,
        charttime=payload.charttime,
        raw_text=payload.raw_text,
        cleaned_text=payload.cleaned_text,
        is_discharge_summary=payload.is_discharge_summary,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_note(db: Session, note_id: int, payload: ClinicalNoteUpdate) -> ClinicalNote:
    """Update a clinical note."""
    record = get_note(db, note_id)
    if payload.category is not None:
        record.category = payload.category
    if "cleaned_text" in payload.model_fields_set:
        record.cleaned_text = payload.cleaned_text
    if payload.is_discharge_summary is not None:
        record.is_discharge_summary = payload.is_discharge_summary
    db.commit()
    db.refresh(record)
    return record


def delete_note(db: Session, note_id: int) -> None:
    """Delete a clinical note."""
    record = get_note(db, note_id)
    db.delete(record)
    db.commit()


# --- Diagnoses ---


def list_diagnoses(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    hadm_id: int | None = None,
    exclude_billing_codes: bool = False,
) -> tuple[list[Diagnosis], int]:
    """List diagnoses with optional billing-code exclusion."""
    stmt = select(Diagnosis)
    count_stmt = select(func.count()).select_from(Diagnosis)

    if hadm_id is not None:
        stmt = stmt.where(Diagnosis.hadm_id == hadm_id)
        count_stmt = count_stmt.where(Diagnosis.hadm_id == hadm_id)
    if exclude_billing_codes:
        stmt = stmt.where(Diagnosis.is_billing_code.is_(False))
        count_stmt = count_stmt.where(Diagnosis.is_billing_code.is_(False))

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(Diagnosis.diag_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_diagnosis(db: Session, diag_id: int) -> Diagnosis:
    """Retrieve a diagnosis by ID."""
    record = db.get(Diagnosis, diag_id)
    if record is None:
        raise NotFoundError(f"Diagnosis {diag_id} not found.")
    return record


def create_diagnosis(db: Session, payload: DiagnosisCreate) -> Diagnosis:
    """Create a diagnosis after verifying parent admission exists."""
    _require_admission(db, payload.hadm_id)
    record = Diagnosis(
        hadm_id=payload.hadm_id,
        icd9_code=payload.icd9_code,
        recorded_time=payload.recorded_time,
        is_billing_code=payload.is_billing_code,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Duplicate diagnosis (hadm_id, icd9_code, is_billing_code) already exists."
        ) from exc
    db.refresh(record)
    return record


def update_diagnosis(
    db: Session, diag_id: int, payload: DiagnosisUpdate
) -> Diagnosis:
    """Update a diagnosis record."""
    record = get_diagnosis(db, diag_id)
    if "recorded_time" in payload.model_fields_set:
        record.recorded_time = payload.recorded_time
    if payload.is_billing_code is not None:
        record.is_billing_code = payload.is_billing_code
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Duplicate diagnosis (hadm_id, icd9_code, is_billing_code) already exists."
        ) from exc
    db.refresh(record)
    return record


def delete_diagnosis(db: Session, diag_id: int) -> None:
    """Delete a diagnosis record."""
    record = get_diagnosis(db, diag_id)
    db.delete(record)
    db.commit()


# --- Medications ---


def list_medications(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    hadm_id: int | None = None,
    is_historical: bool | None = None,
) -> tuple[list[Medication], int]:
    """List medications with optional admission and historical filters."""
    stmt = select(Medication)
    count_stmt = select(func.count()).select_from(Medication)

    if hadm_id is not None:
        stmt = stmt.where(Medication.hadm_id == hadm_id)
        count_stmt = count_stmt.where(Medication.hadm_id == hadm_id)
    if is_historical is not None:
        stmt = stmt.where(Medication.is_historical == is_historical)
        count_stmt = count_stmt.where(Medication.is_historical == is_historical)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(Medication.med_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_medication(db: Session, med_id: int) -> Medication:
    """Retrieve a medication prescription by ID."""
    record = db.get(Medication, med_id)
    if record is None:
        raise NotFoundError(f"Medication {med_id} not found.")
    return record


def create_medication(db: Session, payload: MedicationCreate) -> Medication:
    """Create a medication after verifying admission and optional ingredient_id."""
    _require_admission(db, payload.hadm_id)
    if payload.ingredient_id is not None:
        _require_ingredient(db, payload.ingredient_id)

    record = Medication(
        hadm_id=payload.hadm_id,
        drug_raw=payload.drug_raw,
        ingredient_id=payload.ingredient_id,
        dose=payload.dose,
        route=payload.route,
        starttime=payload.starttime,
        stoptime=payload.stoptime,
        is_historical=payload.is_historical,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_medication(
    db: Session, med_id: int, payload: MedicationUpdate
) -> Medication:
    """Update a medication while validating ingredient_id and stoptime >= starttime."""
    record = get_medication(db, med_id)

    if "ingredient_id" in payload.model_fields_set and payload.ingredient_id is not None:
        _require_ingredient(db, payload.ingredient_id)

    new_stoptime = (
        payload.stoptime if "stoptime" in payload.model_fields_set else record.stoptime
    )
    if new_stoptime is not None and new_stoptime < record.starttime:
        raise DomainValidationError("stoptime cannot precede starttime.")

    if "ingredient_id" in payload.model_fields_set:
        record.ingredient_id = payload.ingredient_id
    if "dose" in payload.model_fields_set:
        record.dose = payload.dose
    if "route" in payload.model_fields_set:
        record.route = payload.route
    if "stoptime" in payload.model_fields_set:
        record.stoptime = payload.stoptime
    if payload.is_historical is not None:
        record.is_historical = payload.is_historical

    db.commit()
    db.refresh(record)
    return record


def delete_medication(db: Session, med_id: int) -> None:
    """Delete a medication prescription."""
    record = get_medication(db, med_id)
    db.delete(record)
    db.commit()
