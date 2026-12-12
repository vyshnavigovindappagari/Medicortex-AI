"""SQLAlchemy 2.x ORM models for the PostgreSQL `ehr` schema."""

from datetime import date, datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..core.database import Base, EHR_SCHEMA, SAFETY_SCHEMA

if TYPE_CHECKING:
    from .safety import DrugIngredient


class Patient(Base):
    """Patient-level demographics and strict 70/15/15 split assignment (`PATIENTS`)."""

    __tablename__ = "patients"
    __table_args__ = (
        CheckConstraint(
            "split_group IN ('train', 'val', 'test')",
            name="valid_split_group",
        ),
        CheckConstraint(
            "dod IS NULL OR dod >= dob",
            name="dod_after_dob",
        ),
        {"schema": EHR_SCHEMA},
    )

    subject_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    gender: Mapped[str] = mapped_column(String(16), nullable=False)
    dob: Mapped[date] = mapped_column(Date, nullable=False)
    dod: Mapped[date | None] = mapped_column(Date, nullable=True)
    split_group: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    admissions: Mapped[list["Admission"]] = relationship(
        "Admission",
        back_populates="patient",
        cascade="all, delete-orphan",
    )


class Admission(Base):
    """Adult hospital admission encounter, index times, and task labels (`ADMISSIONS`)."""

    __tablename__ = "admissions"
    __table_args__ = (
        CheckConstraint(
            "dischtime IS NULL OR dischtime >= admittime",
            name="disch_after_admit",
        ),
        CheckConstraint(
            "deathtime IS NULL OR deathtime >= admittime",
            name="death_after_admit",
        ),
        CheckConstraint(
            "mortality_index_time >= admittime",
            name="mortality_index_after_admit",
        ),
        CheckConstraint(
            "mortality_label IS NULL OR mortality_label IN (0, 1)",
            name="valid_mortality_label",
        ),
        CheckConstraint(
            "readmission_30d_label IS NULL OR readmission_30d_label IN (0, 1)",
            name="valid_readmission_label",
        ),
        {"schema": EHR_SCHEMA},
    )

    hadm_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    subject_id: Mapped[int] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.patients.subject_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    admittime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    dischtime: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    deathtime: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    mortality_index_time: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    mortality_label: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    readmission_30d_label: Mapped[int | None] = mapped_column(
        SmallInteger, nullable=True
    )
    competing_death_flag: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    patient: Mapped["Patient"] = relationship(
        "Patient",
        back_populates="admissions",
    )
    clinical_measurements: Mapped[list["ClinicalMeasurement"]] = relationship(
        "ClinicalMeasurement",
        back_populates="admission",
        cascade="all, delete-orphan",
    )
    clinical_notes: Mapped[list["ClinicalNote"]] = relationship(
        "ClinicalNote",
        back_populates="admission",
        cascade="all, delete-orphan",
    )
    diagnoses: Mapped[list["Diagnosis"]] = relationship(
        "Diagnosis",
        back_populates="admission",
        cascade="all, delete-orphan",
    )
    medications: Mapped[list["Medication"]] = relationship(
        "Medication",
        back_populates="admission",
        cascade="all, delete-orphan",
    )


class ClinicalMeasurement(Base):
    """Pre-index chart vitals and lab measurements (`CHARTEVENTS`, `LABEVENTS`)."""

    __tablename__ = "clinical_measurements"
    __table_args__ = (
        Index("ix_ehr_measurements_hadm_charttime", "hadm_id", "charttime"),
        Index("ix_ehr_measurements_hadm_itemid", "hadm_id", "itemid"),
        {"schema": EHR_SCHEMA},
    )

    measurement_id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    hadm_id: Mapped[int] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.admissions.hadm_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    itemid: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    charttime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    valuenum: Mapped[float | None] = mapped_column(Float, nullable=True)
    standardized_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    unit: Mapped[str | None] = mapped_column(String(32), nullable=True)
    is_out_of_range: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    is_missing_flag: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )

    admission: Mapped["Admission"] = relationship(
        "Admission",
        back_populates="clinical_measurements",
    )


class ClinicalNote(Base):
    """Clinical notes with temporal cutoff and discharge-summary flagging (`NOTEEVENTS`)."""

    __tablename__ = "clinical_notes"
    __table_args__ = (
        Index("ix_ehr_notes_hadm_charttime", "hadm_id", "charttime"),
        {"schema": EHR_SCHEMA},
    )

    note_id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    hadm_id: Mapped[int] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.admissions.hadm_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    charttime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_discharge_summary: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false"), index=True
    )

    admission: Mapped["Admission"] = relationship(
        "Admission",
        back_populates="clinical_notes",
    )


class Diagnosis(Base):
    """ICD-9 diagnosis records distinguishing pre-index context from billing codes."""

    __tablename__ = "diagnoses"
    __table_args__ = (
        UniqueConstraint(
            "hadm_id",
            "icd9_code",
            "is_billing_code",
            name="uq_ehr_diag_hadm_icd9_billing",
        ),
        Index("ix_ehr_diagnoses_hadm_recorded_time", "hadm_id", "recorded_time"),
        {"schema": EHR_SCHEMA},
    )

    diag_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    hadm_id: Mapped[int] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.admissions.hadm_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    icd9_code: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    recorded_time: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    is_billing_code: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false"), index=True
    )

    admission: Mapped["Admission"] = relationship(
        "Admission",
        back_populates="diagnoses",
    )


class Medication(Base):
    """Medication prescriptions normalized to canonical drug ingredients (`PRESCRIPTIONS`)."""

    __tablename__ = "medications"
    __table_args__ = (
        CheckConstraint(
            "stoptime IS NULL OR stoptime >= starttime",
            name="stoptime_after_starttime",
        ),
        Index("ix_ehr_medications_hadm_starttime", "hadm_id", "starttime"),
        {"schema": EHR_SCHEMA},
    )

    med_id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    hadm_id: Mapped[int] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.admissions.hadm_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    drug_raw: Mapped[str] = mapped_column(String(255), nullable=False)
    ingredient_id: Mapped[int | None] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.drug_ingredients.ingredient_id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )
    dose: Mapped[str | None] = mapped_column(String(128), nullable=True)
    route: Mapped[str | None] = mapped_column(String(64), nullable=True)
    starttime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    stoptime: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_historical: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false"), index=True
    )

    admission: Mapped["Admission"] = relationship(
        "Admission",
        back_populates="medications",
    )
    ingredient: Mapped["DrugIngredient | None"] = relationship(
        "DrugIngredient",
        back_populates="medications",
    )
