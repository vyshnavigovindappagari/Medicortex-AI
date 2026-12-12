"""SQLAlchemy 2.x ORM models for the PostgreSQL `safety` schema."""

from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..core.database import Base, SAFETY_SCHEMA

if TYPE_CHECKING:
    from .ehr import Medication


class DrugIngredient(Base):
    """Canonical drug active-ingredient vocabulary for Branch B and safety screening."""

    __tablename__ = "drug_ingredients"
    __table_args__ = {"schema": SAFETY_SCHEMA}

    ingredient_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    drugbank_id: Mapped[str | None] = mapped_column(
        String(32), unique=True, nullable=True, index=True
    )
    rxnorm_cui: Mapped[str | None] = mapped_column(
        String(32), unique=True, nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    medications: Mapped[list["Medication"]] = relationship(
        "Medication",
        back_populates="ingredient",
    )
    contraindication_rules: Mapped[list["ContraindicationRule"]] = relationship(
        "ContraindicationRule",
        back_populates="ingredient",
        cascade="all, delete-orphan",
    )


class DdiRule(Base):
    """Versioned drug-drug interaction rules between canonical drug ingredients."""

    __tablename__ = "ddi_rules"
    __table_args__ = (
        CheckConstraint(
            "ingredient_a_id <> ingredient_b_id",
            name="distinct_ingredients",
        ),
        CheckConstraint(
            "severity IN ('minor', 'moderate', 'major', 'contraindicated')",
            name="valid_severity",
        ),
        UniqueConstraint(
            "ingredient_a_id",
            "ingredient_b_id",
            "source_version",
            name="uq_safety_ddi_pair_version",
        ),
        Index(
            "ix_safety_ddi_rules_pair",
            "ingredient_a_id",
            "ingredient_b_id",
        ),
        {"schema": SAFETY_SCHEMA},
    )

    rule_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ingredient_a_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.drug_ingredients.ingredient_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    ingredient_b_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.drug_ingredients.ingredient_id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )
    severity: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    source_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    ingredient_a: Mapped["DrugIngredient"] = relationship(
        "DrugIngredient",
        foreign_keys=[ingredient_a_id],
    )
    ingredient_b: Mapped["DrugIngredient"] = relationship(
        "DrugIngredient",
        foreign_keys=[ingredient_b_id],
    )


class ContraindicationRule(Base):
    """Deterministic safety rules for allergies, organ function, dosage, route, and indication."""

    __tablename__ = "contraindication_rules"
    __table_args__ = (
        CheckConstraint(
            "rule_type IN ('allergy', 'organ_function', 'dosage', 'route', 'indication', 'contraindication')",
            name="valid_rule_type",
        ),
        CheckConstraint(
            "severity IN ('minor', 'moderate', 'major', 'contraindicated')",
            name="valid_severity",
        ),
        Index(
            "ix_safety_contraindications_ingredient_type",
            "ingredient_id",
            "rule_type",
        ),
        {"schema": SAFETY_SCHEMA},
    )

    contra_id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )
    ingredient_id: Mapped[int] = mapped_column(
        ForeignKey(
            f"{SAFETY_SCHEMA}.drug_ingredients.ingredient_id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    rule_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    condition_spec: Mapped[dict[str, Any]] = mapped_column(
        JSON().with_variant(JSONB, "postgresql"),
        nullable=False,
    )
    severity: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    ingredient: Mapped["DrugIngredient"] = relationship(
        "DrugIngredient",
        back_populates="contraindication_rules",
    )
