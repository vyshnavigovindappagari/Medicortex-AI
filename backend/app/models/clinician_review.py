"""SQLAlchemy 2.x ORM model for persistent Clinician Reviews in `public.clinician_reviews`."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from ..core.database import Base, EHR_SCHEMA


class ClinicianReview(Base):
    """Auditable clinician review record tied to a patient and CDSS assessment."""

    __tablename__ = "clinician_reviews"
    __table_args__ = (
        CheckConstraint(
            "risk_review_status IN ('Pending Review', 'Reviewed', 'Requires Further Assessment')",
            name="valid_risk_review_status",
        ),
        UniqueConstraint(
            "patient_identifier",
            "assessment_identifier",
            name="uq_clinician_reviews_patient_assessment",
        ),
        {"schema": EHR_SCHEMA},
    )

    review_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_identifier: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    subject_id: Mapped[int | None] = mapped_column(
        ForeignKey(f"{EHR_SCHEMA}.patients.subject_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    assessment_identifier: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    clinician_user_id: Mapped[int] = mapped_column(
        ForeignKey("public.users.user_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    clinician_username: Mapped[str] = mapped_column(String(64), nullable=False)
    clinician_full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    clinician_role: Mapped[str] = mapped_column(String(32), nullable=False)
    risk_review_status: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        server_default=text("'Pending Review'"),
    )
    medication_reviews_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB().with_variant(JSON, "sqlite"),
        nullable=False,
    )
    clinical_review_notes: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("''"),
    )
    review_status: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        server_default=text("'Pending Review'"),
    )
    is_synthetic_context: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        server_default=text("true"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
