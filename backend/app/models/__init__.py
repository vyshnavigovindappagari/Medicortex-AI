"""Register all SQLAlchemy ORM models so Base.metadata includes ehr, safety, and users tables."""

from .ehr import (
    Admission,
    ClinicalMeasurement,
    ClinicalNote,
    Diagnosis,
    Medication,
    Patient,
)
from .safety import ContraindicationRule, DdiRule, DrugIngredient
from .user import User, UserRole

__all__ = [
    "User",
    "UserRole",
    "Patient",
    "Admission",
    "ClinicalMeasurement",
    "ClinicalNote",
    "Diagnosis",
    "Medication",
    "DrugIngredient",
    "DdiRule",
    "ContraindicationRule",
]
