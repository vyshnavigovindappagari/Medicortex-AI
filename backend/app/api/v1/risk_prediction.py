"""Clinical Risk Prediction API endpoints for Mortality & 30-Day Readmission (Module 3)."""

from fastapi import APIRouter, Depends

from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import (
    PatientClinicalInput,
    RiskPredictionRequest,
    RiskPredictionResponse,
)
from ...services import clinical_ml_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated

router = APIRouter(prefix="/risk", tags=["Clinical Risk Prediction (Branch A)"])


@router.post(
    "/predict",
    response_model=RiskPredictionResponse,
    summary="Predict mortality and/or 30-day readmission risk with calibrated output",
)
def predict_risk(
    payload: RiskPredictionRequest,
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("risk_predict", max_requests=60, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> RiskPredictionResponse:
    """Run LightGBM, Bio_ClinicalBERT, Late-Fusion MLP, and calibration for selected endpoint(s)."""
    return clinical_ml_service.predict_risk_endpoints(
        payload.patient,
        task=payload.task,
        include_clinical_note=payload.include_clinical_note,
        registry=registry,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )


@router.post(
    "/mortality",
    response_model=RiskPredictionResponse,
    summary="Predict 24h in-hospital mortality risk (calibrated)",
)
def predict_mortality(
    payload: PatientClinicalInput,
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("risk_predict", max_requests=60, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> RiskPredictionResponse:
    """Run 24h landmark in-hospital mortality prediction (discharge summaries rejected)."""
    return clinical_ml_service.predict_risk_endpoints(
        payload,
        task="mortality",
        include_clinical_note=True,
        registry=registry,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )


@router.post(
    "/readmission",
    response_model=RiskPredictionResponse,
    summary="Predict 30-day hospital readmission risk (calibrated)",
)
def predict_readmission(
    payload: PatientClinicalInput,
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("risk_predict", max_requests=60, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> RiskPredictionResponse:
    """Run discharge-landmark 30-day readmission prediction."""
    return clinical_ml_service.predict_risk_endpoints(
        payload,
        task="readmission_30d",
        include_clinical_note=True,
        registry=registry,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )
