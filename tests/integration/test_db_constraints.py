"""Integration tests for PostgreSQL ORM relationships and constraints using synthetic data."""

from collections.abc import Generator
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.database import EHR_SCHEMA, SAFETY_SCHEMA, engine
from backend.app.models import (
    Admission,
    ClinicalMeasurement,
    ClinicalNote,
    ContraindicationRule,
    DdiRule,
    Diagnosis,
    DrugIngredient,
    Medication,
    Patient,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a PostgreSQL session wrapped in a transaction that always rolls back."""
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def test_postgres_tables_exist_in_expected_schemas() -> None:
    """Verify all migrated tables exist in PostgreSQL ehr and safety schemas."""
    inspector = inspect(engine)
    ehr_tables = set(inspector.get_table_names(schema=EHR_SCHEMA))
    safety_tables = set(inspector.get_table_names(schema=SAFETY_SCHEMA))

    assert {
        "patients",
        "admissions",
        "clinical_measurements",
        "clinical_notes",
        "diagnoses",
        "medications",
    }.issubset(ehr_tables)
    assert {
        "drug_ingredients",
        "ddi_rules",
        "contraindication_rules",
    }.issubset(safety_tables)


def test_synthetic_ehr_and_safety_relationships(db_session: Session) -> None:
    """Verify synthetic records persist and traverse relationships across schemas."""
    admit_ts = datetime(2025, 1, 10, 8, 0, tzinfo=timezone.utc)
    patient = Patient(
        gender="F",
        dob=date(1965, 5, 14),
        dod=None,
        split_group="train",
    )
    db_session.add(patient)
    db_session.flush()

    admission = Admission(
        subject_id=patient.subject_id,
        admittime=admit_ts,
        dischtime=admit_ts + timedelta(days=4),
        deathtime=None,
        mortality_index_time=admit_ts + timedelta(hours=24),
        mortality_label=0,
        readmission_30d_label=0,
        competing_death_flag=False,
    )
    db_session.add(admission)
    db_session.flush()

    ing_a = DrugIngredient(
        drugbank_id="DB_SYNTH_001",
        rxnorm_cui="RX_SYNTH_001",
        name="synthetic_warfarin",
    )
    ing_b = DrugIngredient(
        drugbank_id="DB_SYNTH_002",
        rxnorm_cui="RX_SYNTH_002",
        name="synthetic_aspirin",
    )
    db_session.add_all([ing_a, ing_b])
    db_session.flush()

    ddi = DdiRule(
        ingredient_a_id=ing_a.ingredient_id,
        ingredient_b_id=ing_b.ingredient_id,
        severity="major",
        description="Synthetic bleeding risk interaction.",
        source_version="synthetic-v1",
    )
    contra = ContraindicationRule(
        ingredient_id=ing_a.ingredient_id,
        rule_type="organ_function",
        condition_spec={"inr_gt": 4.0},
        severity="contraindicated",
        description="Synthetic elevated INR contraindication.",
    )
    measurement = ClinicalMeasurement(
        hadm_id=admission.hadm_id,
        itemid=220045,
        category="vital",
        charttime=admit_ts + timedelta(hours=2),
        valuenum=82.0,
        standardized_value=0.1,
        unit="bpm",
        is_out_of_range=False,
        is_missing_flag=False,
    )
    note = ClinicalNote(
        hadm_id=admission.hadm_id,
        category="Nursing",
        charttime=admit_ts + timedelta(hours=4),
        raw_text="Synthetic pre-index progress note.",
        cleaned_text="synthetic pre index progress note",
        is_discharge_summary=False,
    )
    diagnosis = Diagnosis(
        hadm_id=admission.hadm_id,
        icd9_code="42731",
        recorded_time=admit_ts + timedelta(hours=3),
        is_billing_code=False,
    )
    medication = Medication(
        hadm_id=admission.hadm_id,
        drug_raw="Synthetic Warfarin 5mg PO",
        ingredient_id=ing_a.ingredient_id,
        dose="5 mg",
        route="PO",
        starttime=admit_ts + timedelta(hours=6),
        stoptime=admit_ts + timedelta(days=2),
        is_historical=False,
    )
    db_session.add_all([ddi, contra, measurement, note, diagnosis, medication])
    db_session.flush()

    assert len(patient.admissions) == 1
    assert admission.patient.subject_id == patient.subject_id
    assert admission.clinical_measurements[0].itemid == 220045
    assert admission.clinical_notes[0].is_discharge_summary is False
    assert admission.diagnoses[0].icd9_code == "42731"
    assert admission.medications[0].ingredient is not None
    assert admission.medications[0].ingredient.name == "synthetic_warfarin"
    assert ddi.ingredient_a.name == "synthetic_warfarin"
    assert ddi.ingredient_b.name == "synthetic_aspirin"
    assert ing_a.contraindication_rules[0].condition_spec == {"inr_gt": 4.0}


def test_check_and_unique_constraints_enforced(db_session: Session) -> None:
    """Verify PostgreSQL check, unique, and foreign key constraints reject invalid rows."""
    # Invalid split_group check constraint
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                Patient(gender="M", dob=date(1970, 1, 1), split_group="invalid_split")
            )
            db_session.flush()

    # Valid parent patient and admission for downstream constraint tests
    admit_ts = datetime(2025, 2, 1, 10, 0, tzinfo=timezone.utc)
    patient = Patient(gender="M", dob=date(1970, 1, 1), split_group="val")
    db_session.add(patient)
    db_session.flush()

    # Invalid dischtime < admittime check constraint
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                Admission(
                    subject_id=patient.subject_id,
                    admittime=admit_ts,
                    dischtime=admit_ts - timedelta(hours=1),
                    mortality_index_time=admit_ts + timedelta(hours=24),
                )
            )
            db_session.flush()

    admission = Admission(
        subject_id=patient.subject_id,
        admittime=admit_ts,
        mortality_index_time=admit_ts + timedelta(hours=24),
    )
    db_session.add(admission)
    db_session.flush()

    # Invalid stoptime < starttime check constraint
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                Medication(
                    hadm_id=admission.hadm_id,
                    drug_raw="Synthetic Drug",
                    starttime=admit_ts + timedelta(hours=5),
                    stoptime=admit_ts + timedelta(hours=1),
                )
            )
            db_session.flush()

    # Unique diagnosis constraint (hadm_id, icd9_code, is_billing_code)
    db_session.add(
        Diagnosis(hadm_id=admission.hadm_id, icd9_code="25000", is_billing_code=False)
    )
    db_session.flush()
    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                Diagnosis(
                    hadm_id=admission.hadm_id, icd9_code="25000", is_billing_code=False
                )
            )
            db_session.flush()

    # Self-DDI check constraint and foreign key check
    ing = DrugIngredient(name="synthetic_metformin")
    db_session.add(ing)
    db_session.flush()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                DdiRule(
                    ingredient_a_id=ing.ingredient_id,
                    ingredient_b_id=ing.ingredient_id,
                    severity="minor",
                    description="Invalid self DDI",
                    source_version="v1",
                )
            )
            db_session.flush()

    with pytest.raises(IntegrityError):
        with db_session.begin_nested():
            db_session.add(
                ContraindicationRule(
                    ingredient_id=ing.ingredient_id,
                    rule_type="invalid_type",
                    condition_spec={},
                    severity="major",
                    description="Invalid rule type",
                )
            )
            db_session.flush()
