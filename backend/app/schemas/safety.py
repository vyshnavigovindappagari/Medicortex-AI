"""Pydantic v2 schemas for the safety reference tables."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SafetySeverity = Literal["minor", "moderate", "major", "contraindicated"]
ContraRuleType = Literal[
    "allergy",
    "organ_function",
    "dosage",
    "route",
    "indication",
    "contraindication",
]


class DrugIngredientCreate(BaseModel):
    """Payload to create a canonical drug ingredient."""

    model_config = ConfigDict(extra="forbid")

    drugbank_id: str | None = Field(default=None, max_length=32)
    rxnorm_cui: str | None = Field(default=None, max_length=32)
    name: str = Field(min_length=1, max_length=255)


class DrugIngredientUpdate(BaseModel):
    """Payload to update a canonical drug ingredient."""

    model_config = ConfigDict(extra="forbid")

    drugbank_id: str | None = Field(default=None, max_length=32)
    rxnorm_cui: str | None = Field(default=None, max_length=32)
    name: str | None = Field(default=None, min_length=1, max_length=255)


class DrugIngredientRead(BaseModel):
    """Serialized drug ingredient."""

    model_config = ConfigDict(from_attributes=True)

    ingredient_id: int
    drugbank_id: str | None
    rxnorm_cui: str | None
    name: str
    created_at: datetime


class DdiRuleCreate(BaseModel):
    """Payload to create a drug-drug interaction rule."""

    model_config = ConfigDict(extra="forbid")

    ingredient_a_id: int
    ingredient_b_id: int
    severity: SafetySeverity
    description: str = Field(min_length=1)
    source_version: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_distinct_ingredients(self) -> "DdiRuleCreate":
        if self.ingredient_a_id == self.ingredient_b_id:
            raise ValueError("ingredient_a_id and ingredient_b_id must be distinct.")
        return self


class DdiRuleRead(BaseModel):
    """Serialized drug-drug interaction rule."""

    model_config = ConfigDict(from_attributes=True)

    rule_id: int
    ingredient_a_id: int
    ingredient_b_id: int
    severity: SafetySeverity
    description: str
    source_version: str
    created_at: datetime


class ContraindicationRuleCreate(BaseModel):
    """Payload to create a patient-specific contraindication rule."""

    model_config = ConfigDict(extra="forbid")

    ingredient_id: int
    rule_type: ContraRuleType
    condition_spec: dict[str, Any]
    severity: SafetySeverity
    description: str = Field(min_length=1)


class ContraindicationRuleRead(BaseModel):
    """Serialized contraindication rule."""

    model_config = ConfigDict(from_attributes=True)

    contra_id: int
    ingredient_id: int
    rule_type: ContraRuleType
    condition_spec: dict[str, Any]
    severity: SafetySeverity
    description: str
    created_at: datetime


class SafetyRuleStatusResponse(BaseModel):
    """Runtime safety rule availability and provenance summary."""

    active_rule_source: str
    is_synthetic_rules: bool
    available: bool
    db_connected: bool
    db_ingredient_count: int | None = None
    db_ddi_rule_count: int | None = None
    db_contraindication_rule_count: int | None = None
    active_ingredient_count: int
    active_ddi_rule_count: int
    active_contraindication_rule_count: int
    db_error: str | None = None
