"""Patient clinical context validation & leakage-control endpoint (Module 2)."""

from fastapi import APIRouter, Depends

from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import PatientClinicalInput, PatientValidationResponse
from ...services import clinical_ml_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated

router = APIRouter(prefix="/clinical-inputs", tags=["Clinical Input Validation"])


@router.post(
    "/validate",
    response_model=PatientValidationResponse,
    summary="Validate pre-index patient clinical snapshot and leakage constraints",
)
def validate_clinical_input(
    payload: PatientClinicalInput,
    _: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("clinical_validate", max_requests=120, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> PatientValidationResponse:
    """Validate vitals, labs, pre-index diagnoses, historical medications, and temporal rules."""
    return clinical_ml_service.validate_patient_clinical_input(payload, registry)
