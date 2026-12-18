"""Service layer for ehr.patients CRUD and split-group queries."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ml.data_pipeline.item_mapping import load_clinical_mappings

from ..models.ehr import (
    Admission,
    ClinicalMeasurement,
    ClinicalNote,
    Diagnosis,
    Medication,
    Patient,
)
from ..schemas.patient import (
    PatientClinicalContextRead,
    PatientCreate,
    PatientUpdate,
    SplitGroup,
)
from .exceptions import ConflictError, DomainValidationError, NotFoundError

_CANONICAL_VITALS_LABS: tuple[str, ...] = (
    "heart_rate",
    "systolic_bp",
    "respiratory_rate",
    "temperature",
    "spo2",
    "creatinine",
    "glucose",
    "sodium",
    "hematocrit",
    "wbc",
    "inr",
)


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


def get_patient_clinical_context(
    db: Session,
    subject_id: int,
    *,
    hadm_id: int | None = None,
) -> PatientClinicalContextRead:
    """Assemble strictly patient- and pre-index-scoped clinical context from PostgreSQL EHR."""
    patient = get_patient(db, subject_id)

    admission: Admission | None = None
    if hadm_id is not None:
        admission = db.get(Admission, hadm_id)
        if admission is None:
            raise NotFoundError(f"Admission {hadm_id} not found.")
        if admission.subject_id != subject_id:
            raise PermissionError(
                f"Admission {hadm_id} does not belong to patient subject_id={subject_id}."
            )
    else:
        admission = (
            db.execute(
                select(Admission)
                .where(Admission.subject_id == subject_id)
                .order_by(Admission.admittime.desc(), Admission.hadm_id.desc())
            )
            .scalars()
            .first()
        )

    vitals_and_labs: dict[str, float | None] = {k: None for k in _CANONICAL_VITALS_LABS}
    timestamped_measurements: list[dict[str, Any]] = []
    pre_index_diagnoses: list[dict[str, Any]] = []
    historical_medications: list[dict[str, Any]] = []
    active_ids: list[int] = []
    clinical_note_available = False
    clinical_note_charttime: datetime | None = None

    if admission is not None:
        idx_t = admission.mortality_index_time
        try:
            item_map = load_clinical_mappings()["measurements"]
        except Exception:
            item_map = {}

        meas_rows = (
            db.execute(
                select(ClinicalMeasurement)
                .where(
                    ClinicalMeasurement.hadm_id == admission.hadm_id,
                    ClinicalMeasurement.charttime < idx_t,
                    ClinicalMeasurement.is_missing_flag.is_(False),
                )
                .order_by(ClinicalMeasurement.charttime.desc(), ClinicalMeasurement.measurement_id.desc())
            )
            .scalars()
            .all()
        )
        for m in meas_rows:
            val = m.standardized_value if m.standardized_value is not None else m.valuenum
            if val is None:
                continue
            spec = item_map.get(int(m.itemid))
            feat_name = str(spec["name"]).lower() if spec else str(m.category).strip().lower()
            if feat_name in vitals_and_labs and vitals_and_labs[feat_name] is None:
                vitals_and_labs[feat_name] = float(val)
            if feat_name in _CANONICAL_VITALS_LABS and len(timestamped_measurements) < 30:
                timestamped_measurements.append(
                    {
                        "name": feat_name,
                        "value": float(val),
                        "charttime": m.charttime.isoformat(),
                        "unit": m.unit,
                    }
                )

        diag_rows = (
            db.execute(
                select(Diagnosis)
                .where(
                    Diagnosis.hadm_id == admission.hadm_id,
                    Diagnosis.is_billing_code.is_(False),
                )
                .order_by(Diagnosis.recorded_time.asc(), Diagnosis.diag_id.asc())
            )
            .scalars()
            .all()
        )
        for d in diag_rows:
            if d.recorded_time is not None and d.recorded_time >= idx_t:
                continue
            pre_index_diagnoses.append(
                {
                    "icd_code": d.icd9_code,
                    "recorded_time": d.recorded_time.isoformat() if d.recorded_time else None,
                    "is_billing_code": False,
                }
            )

        med_rows = (
            db.execute(
                select(Medication)
                .where(
                    Medication.hadm_id == admission.hadm_id,
                    Medication.starttime < idx_t,
                )
                .order_by(Medication.starttime.desc(), Medication.med_id.desc())
            )
            .scalars()
            .all()
        )
        for med in med_rows:
            if med.ingredient_id is not None and med.ingredient_id not in active_ids:
                active_ids.append(int(med.ingredient_id))
            historical_medications.append(
                {
                    "ingredient_id": med.ingredient_id,
                    "drug_name": med.drug_raw,
                    "starttime": med.starttime.isoformat(),
                    "is_historical": bool(med.is_historical),
                    "dose_mg": None,
                    "route": med.route,
                }
            )

        note_row = (
            db.execute(
                select(ClinicalNote)
                .where(
                    ClinicalNote.hadm_id == admission.hadm_id,
                    ClinicalNote.charttime < idx_t,
                    ClinicalNote.is_discharge_summary.is_(False),
                )
                .order_by(ClinicalNote.charttime.desc(), ClinicalNote.note_id.desc())
            )
            .scalars()
            .first()
        )
        if note_row is not None and (note_row.cleaned_text or note_row.raw_text):
            clinical_note_available = True
            clinical_note_charttime = note_row.charttime

    ref_dt = admission.admittime.date() if admission is not None else datetime.now(timezone.utc).date()
    age_years = (ref_dt - patient.dob).days / 365.25
    is_age_89_plus = age_years >= 89.0
    clamped_age = round(min(120.0, max(18.0, age_years)), 1)

    available_labs = [k for k, v in vitals_and_labs.items() if v is not None]
    missing_fields: list[str] = []
    if admission is None:
        missing_fields.append("No EHR hospital admission record found for this patient.")
    if not pre_index_diagnoses:
        missing_fields.append("No pre-index diagnoses recorded in EHR.")
    if not historical_medications:
        missing_fields.append("Medication history undocumented (active_ingredient_ids unknown).")
    missing_fields.append(
        "Allergy history is not stored in ehr.patients schema (known_allergy_classes=unknown; cannot assume absent)."
    )
    if not available_labs:
        missing_fields.append("No pre-index vitals or laboratory measurements recorded in EHR.")
    if not clinical_note_available:
        missing_fields.append("No pre-index clinical notes recorded in EHR.")

    return PatientClinicalContextRead(
        subject_id=patient.subject_id,
        patient_key=f"patient-{patient.subject_id}",
        gender=patient.gender,
        dob=patient.dob,
        age_at_admission=clamped_age if age_years >= 18.0 else None,
        is_age_89_plus=is_age_89_plus,
        hadm_id=admission.hadm_id if admission else None,
        admission_time=admission.admittime if admission else None,
        prediction_index_time=admission.mortality_index_time if admission else None,
        vitals_and_labs=vitals_and_labs,
        timestamped_measurements=timestamped_measurements,
        pre_index_diagnoses=pre_index_diagnoses,
        historical_medications=historical_medications,
        active_ingredient_ids=sorted(active_ids) if active_ids else None,
        known_allergy_classes=None,
        clinical_note_available=clinical_note_available,
        clinical_note_charttime=clinical_note_charttime,
        data_availability={
            "has_admission": admission is not None,
            "has_diagnoses": len(pre_index_diagnoses) > 0,
            "has_medications": len(historical_medications) > 0,
            "has_measurements": len(available_labs) > 0,
            "has_allergies": False,
            "has_notes": clinical_note_available,
            "available_vitals_labs_count": len(available_labs),
            "total_vitals_labs_expected": len(_CANONICAL_VITALS_LABS),
        },
        missing_fields=missing_fields,
        clinical_notice=(
            "Pre-index EHR patient context (synthetic research scope). Missing data is kept unknown "
            "and never assumed normal or allergy-free."
        ),
    )
