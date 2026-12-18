"""Version 1 API router aggregating all v1 endpoint modules."""

from fastapi import APIRouter

from .admissions import router as admissions_router
from .auth import router as auth_router
from .clinical_measurements import router as measurements_router
from .clinical_notes import router as notes_router
from .clinical_validation import router as clinical_validation_router
from .decision_support import router as decision_support_router
from .diagnoses import router as diagnoses_router
from .explainability import router as explainability_router
from .health import router as health_router
from .medication_cdss import router as medication_cdss_router
from .medication_intelligence import router as medication_intelligence_router
from .medication_reviews import router as medication_reviews_router
from .medications import router as medications_router
from .models_metadata import router as models_metadata_router
from .patient_medication_support import router as patient_medication_support_router
from .patients import router as patients_router
from .predictions import router as predictions_router
from .rag import router as rag_router
from .risk_prediction import router as risk_prediction_router
from .safety import router as safety_router
from .users import router as users_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(users_router)
api_router.include_router(patients_router)
api_router.include_router(admissions_router)
api_router.include_router(measurements_router)
api_router.include_router(notes_router)
api_router.include_router(diagnoses_router)
api_router.include_router(medications_router)
api_router.include_router(safety_router)
api_router.include_router(clinical_validation_router)
api_router.include_router(risk_prediction_router)
api_router.include_router(medication_cdss_router)
api_router.include_router(medication_intelligence_router)
api_router.include_router(medication_reviews_router)
api_router.include_router(patient_medication_support_router)
api_router.include_router(explainability_router)
api_router.include_router(decision_support_router)
api_router.include_router(predictions_router)
api_router.include_router(models_metadata_router)
api_router.include_router(rag_router)
