"""Medication Candidate Ranking & Deterministic Safety Screening APIs (Modules 4 & 5)."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...core.rate_limit import rate_limit
from ...models.user import User
from ...schemas.clinical_support import (
    MedicationRecommendationResponse,
    MedicationRecommendRequest,
    SafetyScreenCandidateInput,
    SafetyScreenResponse,
)
from ...services import clinical_ml_service
from ...services.model_registry import ModelRegistry, get_model_registry
from ..deps import require_authenticated

router = APIRouter(prefix="/cdss", tags=["Medication Ranking & Safety Screening (Branch B)"])


@router.post(
    "/medications/recommend",
    response_model=MedicationRecommendationResponse,
    summary="Rank medication candidates inductively with deterministic safety screening",
)
def recommend_medications(
    payload: MedicationRecommendRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("med_recommend", max_requests=60, window_seconds=60)),
    registry: ModelRegistry = Depends(get_model_registry),
) -> MedicationRecommendationResponse:
    """Score unseen-patient medication candidates via GraphSAGE+BPR and screen via SafetyScreener."""
    return clinical_ml_service.recommend_medications_with_safety(
        payload.patient,
        top_k=payload.top_k,
        rule_source_mode=payload.rule_source_mode,
        db=db,
        registry=registry,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )


@router.post(
    "/safety/screen",
    response_model=SafetyScreenResponse,
    summary="Run deterministic DDI & contraindication screening independently of ML",
)
def screen_medication_safety(
    payload: SafetyScreenCandidateInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_authenticated),
    __: None = Depends(rate_limit("safety_screen", max_requests=120, window_seconds=60)),
) -> SafetyScreenResponse:
    """Screen candidate ingredient IDs deterministically against DDI, allergy, organ, dose, route rules."""
    return clinical_ml_service.screen_candidates_only(
        payload.candidate_ingredient_ids,
        payload.patient,
        rule_source_mode=payload.rule_source_mode,
        db=db,
        user_id=current_user.user_id,
        user_role=current_user.role,
    )
