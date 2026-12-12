"""Unit tests for SQLAlchemy 2.x ORM metadata and safe database URL resolution."""

from backend.app.core.config import Settings
from backend.app.core.database import Base, EHR_SCHEMA, SAFETY_SCHEMA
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
    User,
)


def test_all_nine_models_registered_in_metadata() -> None:
    """Verify all EHR, Safety, and User ORM models register under expected schemas."""
    expected_tables = {
        f"{EHR_SCHEMA}.patients",
        f"{EHR_SCHEMA}.admissions",
        f"{EHR_SCHEMA}.clinical_measurements",
        f"{EHR_SCHEMA}.clinical_notes",
        f"{EHR_SCHEMA}.diagnoses",
        f"{EHR_SCHEMA}.medications",
        f"{SAFETY_SCHEMA}.drug_ingredients",
        f"{SAFETY_SCHEMA}.ddi_rules",
        f"{SAFETY_SCHEMA}.contraindication_rules",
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
