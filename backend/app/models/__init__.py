"""Register all SQLAlchemy ORM models so Base.metadata includes ehr, safety, and users tables."""

from .clinician_review import ClinicianReview
from .ehr import (
    Admission,
    ClinicalMeasurement,
    ClinicalNote,
    Diagnosis,
    Medication,
    Patient,
)
from .medication_intelligence import (
    MedicationCandidateDecision,
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationKgEdge,
    MedicationRegulatoryApproval,
    PatientMedicationAssessment,
    PatientMedicationCandidate,
)
from .safety import ContraindicationRule, DdiRule, DrugIngredient
from .user import User, UserRole

__all__ = [
    "User",
    "UserRole",
    "ClinicianReview",
    "MedicationCandidateDecision",
    "MedicationEvidenceSource",
    "MedicationIntelligenceCandidate",
    "MedicationKgEdge",
    "MedicationRegulatoryApproval",
    "PatientMedicationAssessment",
    "PatientMedicationCandidate",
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
