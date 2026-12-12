"""Unified Clinical Decision Support & Model Status APIs (Modules 1 & 7)."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import (
    ModelStatusResponse,
    UnifiedCdssResponse,
    UnifiedExplainRequest,
)
from ...services import clinical_ml_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated

router = APIRouter(prefix="/decision-support", tags=["Unified Clinical Decision Support"])


@router.get(
    "/models/status",
    response_model=ModelStatusResponse,
    summary="Inspect loaded ML models and saved checkpoint readiness",
)
def get_models_status(
    _: User = Depends(require_authenticated),
    registry: ModelRegistry = Depends(get_model_registry),
) -> ModelStatusResponse:
    """Return non-sensitive diagnostic status for Branch A, Branch B, and XAI artifacts."""
    return ModelStatusResponse(**registry.status())


@router.post(
    "/assess",
    response_model=UnifiedCdssResponse,
    summary="Unified clinical risk, medication candidate, safety, and XAI assessment",
)
def assess_patient_cdss(
    payload: UnifiedExplainRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("cdss_assess", max_requests=15, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> UnifiedCdssResponse:
    """Combine Branch A risk assessment, Branch B Medication Candidates, SafetyScreener, and XAI."""
    return clinical_ml_service.unified_clinical_decision_support(
        payload.patient,
        risk_task=payload.risk_task,
        top_k_medications=payload.top_k_medications,
        shap_top_k=payload.shap_top_k,
        ig_n_steps=payload.ig_n_steps,
        gnn_epochs=payload.gnn_epochs,
        rule_source_mode=payload.rule_source_mode,
        db=db,
        registry=registry,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )
