"""Unit tests for SQLAlchemy 2.x ORM metadata and safe database URL resolution."""

import os
import subprocess
import sys

import pytest

from backend.app.core.config import Settings
from backend.app.core.database import Base, EHR_SCHEMA, SAFETY_SCHEMA
from backend.app.models import (
    Admission,
    ClinicalMeasurement,
    ClinicalNote,
    ClinicianReview,
    ContraindicationRule,
    DdiRule,
    Diagnosis,
    DrugIngredient,
    Medication,
    MedicationCandidateDecision,
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationKgEdge,
    MedicationRegulatoryApproval,
    Patient,
    PatientMedicationAssessment,
    PatientMedicationCandidate,
    User,
)


def test_all_nine_models_registered_in_metadata() -> None:
    """Verify all EHR, Safety, User, and Phase 17 ORM models register under expected schemas."""
    expected_tables = {
        f"{EHR_SCHEMA}.patients",
        f"{EHR_SCHEMA}.admissions",
        f"{EHR_SCHEMA}.clinical_measurements",
        f"{EHR_SCHEMA}.clinical_notes",
        f"{EHR_SCHEMA}.diagnoses",
        f"{EHR_SCHEMA}.medications",
        f"{EHR_SCHEMA}.clinician_reviews",
        f"{EHR_SCHEMA}.medication_candidate_decisions",
        f"{EHR_SCHEMA}.patient_medication_assessments",
        f"{EHR_SCHEMA}.patient_medication_candidates",
        f"{SAFETY_SCHEMA}.drug_ingredients",
        f"{SAFETY_SCHEMA}.ddi_rules",
        f"{SAFETY_SCHEMA}.contraindication_rules",
        f"{SAFETY_SCHEMA}.medication_evidence_sources",
        f"{SAFETY_SCHEMA}.medication_intelligence_candidates",
        f"{SAFETY_SCHEMA}.medication_regulatory_approvals",
        f"{SAFETY_SCHEMA}.medication_kg_edges",
        "public.users",
    }
    assert set(Base.metadata.tables.keys()) == expected_tables


def test_model_table_schemas_and_primary_keys() -> None:
    """Verify schema placement and primary key columns for every ORM model."""
    model_expectations = [
        (Patient, EHR_SCHEMA, ("subject_id",)),
        (Admission, EHR_SCHEMA, ("hadm_id",)),
        (ClinicalMeasurement, EHR_SCHEMA, ("measurement_id",)),
        (ClinicalNote, EHR_SCHEMA, ("note_id",)),
        (Diagnosis, EHR_SCHEMA, ("diag_id",)),
        (Medication, EHR_SCHEMA, ("med_id",)),
        (DrugIngredient, SAFETY_SCHEMA, ("ingredient_id",)),
        (DdiRule, SAFETY_SCHEMA, ("rule_id",)),
        (ContraindicationRule, SAFETY_SCHEMA, ("contra_id",)),
        (User, "public", ("user_id",)),
        (ClinicianReview, EHR_SCHEMA, ("review_id",)),
        (MedicationEvidenceSource, SAFETY_SCHEMA, ("source_id",)),
        (MedicationIntelligenceCandidate, SAFETY_SCHEMA, ("candidate_id",)),
        (MedicationRegulatoryApproval, SAFETY_SCHEMA, ("approval_id",)),
        (MedicationKgEdge, SAFETY_SCHEMA, ("edge_id",)),
        (MedicationCandidateDecision, EHR_SCHEMA, ("decision_id",)),
        (PatientMedicationAssessment, EHR_SCHEMA, ("assessment_id",)),
        (PatientMedicationCandidate, EHR_SCHEMA, ("patient_candidate_id",)),
    ]
    for model, expected_schema, expected_pk in model_expectations:
        table = model.__table__
        assert table.schema == expected_schema
        pk_cols = tuple(col.name for col in table.primary_key.columns)
        assert pk_cols == expected_pk


def test_build_database_url_encodes_special_characters() -> None:
    """Verify URL.create safely encodes special characters like '@' in passwords."""
    cfg = Settings(
        _env_file=None,
        POSTGRES_HOST="localhost",
        POSTGRES_PORT=5432,
        POSTGRES_DB="test_db",
        POSTGRES_USER="test_user",
        POSTGRES_PASSWORD="Pass@Word#1",
        DATABASE_URL="postgresql+psycopg://test_user:Pass@Word#1@localhost:5432/test_db",
    )
    url = cfg.build_database_url()
    assert url.drivername == "postgresql+psycopg"
    assert url.host == "localhost"
    assert url.database == "test_db"
    assert url.password == "Pass@Word#1"
    rendered = url.render_as_string(hide_password=False)
    assert "Pass%40Word%231@localhost:5432/test_db" in rendered
    assert "Pass@Word#1" not in cfg.safe_database_summary


def test_orm_imports_do_not_require_db_credentials_while_engine_creation_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure importing ORM metadata is credential-free while get_engine() fails safely."""
    from backend.app.core import database

    env = os.environ.copy()
    env["POSTGRES_USER"] = ""
    env["POSTGRES_PASSWORD"] = ""
    env["DATABASE_URL"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import backend.app.models, backend.app.services.clinical_ml_service; "
                "from backend.app.core.database import Base; assert len(Base.metadata.tables) == 18"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    empty_cfg = Settings(
        _env_file=None,
        POSTGRES_USER="",
        POSTGRES_PASSWORD="",
        DATABASE_URL=None,
    )
    monkeypatch.setattr(database, "settings", empty_cfg)
    monkeypatch.setattr(database, "_ENGINE", None)
    monkeypatch.setattr(database, "_SESSION_FACTORY", None)
    with pytest.raises(ValueError, match="Database credentials are not configured"):
        database.get_engine()
