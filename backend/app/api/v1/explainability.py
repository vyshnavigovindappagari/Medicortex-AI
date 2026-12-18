"""Explainable AI (XAI) API endpoints for SHAP, Integrated Gradients, and GNNExplainer (Module 6)."""

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import (
    GnnExplainRequest,
    IgExplainRequest,
    ShapExplainRequest,
    UnifiedExplainRequest,
)
from ...services import clinical_ml_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated

router = APIRouter(prefix="/xai", tags=["Explainable AI (Phase 8)"])


@router.post(
    "/shap",
    summary="Generate LightGBM TreeSHAP patient-level explanation",
)
def explain_shap(
    payload: ShapExplainRequest,
    _: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("xai_shap", max_requests=60, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Explain LightGBM mortality or 30-day readmission predictions using SHAP."""
    return clinical_ml_service.explain_shap_for_patient(
        payload.patient,
        task=payload.task,
        top_k_features=payload.top_k_features,
        registry=registry,
    )


@router.post(
    "/integrated-gradients",
    summary="Generate Bio_ClinicalBERT Integrated Gradients redacted token attributions",
)
def explain_integrated_gradients(
    payload: IgExplainRequest,
    _: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("xai_ig", max_requests=20, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Explain Bio_ClinicalBERT note signal with Captum LayerIntegratedGradients (no raw text logged/returned)."""
    return clinical_ml_service.explain_ig_for_patient(
        payload.patient,
        task=payload.task,
        n_steps=payload.n_steps,
        top_k_tokens=payload.top_k_tokens,
        registry=registry,
    )


@router.post(
    "/gnn-explainer",
    summary="Generate heterogeneous GNNExplainer evidence for a medication candidate",
)
def explain_gnn(
    payload: GnnExplainRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("xai_gnn", max_requests=30, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Explain GraphSAGE+BPR patient-diagnosis-medication ranking while preserving safety rules."""
    return clinical_ml_service.explain_gnn_for_patient(
        payload.patient,
        target_ingredient_id=payload.target_ingredient_id,
        epochs=payload.epochs,
        top_k_edges=payload.top_k_edges,
        rule_source_mode=payload.rule_source_mode,
        db=db,
        registry=registry,
    )


@router.post(
    "/unified",
    summary="Generate unified patient explanations (risk and medication kept separate)",
)
def explain_unified(
    payload: UnifiedExplainRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("xai_unified", max_requests=15, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> dict[str, Any]:
    """Return separated Branch A risk explanations and Branch B medication-ranking explanations."""
    res = clinical_ml_service.unified_clinical_decision_support(
        payload.patient,
        risk_task=payload.risk_task,
        top_k_medications=payload.top_k_medications,
        shap_top_k=payload.shap_top_k,
        ig_n_steps=payload.ig_n_steps,
        gnn_epochs=payload.gnn_epochs,
        rule_source_mode=payload.rule_source_mode,
        db=db,
        registry=registry,
        record_history=False,
    )
    return {
        "generated_at_utc": res.generated_at_utc,
        "is_synthetic": res.is_synthetic,
        "is_synthetic_rules": res.is_synthetic_rules,
        "risk_prediction_explanations": res.risk_prediction_explanations,
        "medication_ranking_explanations": res.medication_ranking_explanations,
        "missing_information_warnings": res.missing_information_warnings,
        "unified_narrative_summary": res.unified_narrative_summary,
    }
