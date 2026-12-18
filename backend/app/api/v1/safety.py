"""API endpoints for safety reference vocabulary, DDI rules, and contraindications."""

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ...core.database import get_db
from ...models.safety import ContraindicationRule, DdiRule, DrugIngredient
from ...models.user import User
from ...schemas.common import PaginatedResponse
from ...schemas.safety import (
    ContraRuleType,
    ContraindicationRuleCreate,
    ContraindicationRuleRead,
    DdiRuleCreate,
    DdiRuleRead,
    DrugIngredientCreate,
    DrugIngredientRead,
    DrugIngredientUpdate,
    SafetyRuleStatusResponse,
)
from ...services import clinical_ml_service, safety_service
from ..deps import require_admin, require_authenticated

router = APIRouter(prefix="/safety", tags=["Drug Safety Reference"])


@router.get(
    "/status",
    response_model=SafetyRuleStatusResponse,
    summary="Inspect active safety rule source and rule counts",
)
def get_safety_status(
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> SafetyRuleStatusResponse:
    """Return PostgreSQL safety table counts alongside active fallback fixture status."""
    return SafetyRuleStatusResponse(**clinical_ml_service.get_safety_rule_status(db))


# --- Drug Ingredients ---


@router.get(
    "/ingredients",
    response_model=PaginatedResponse[DrugIngredientRead],
    summary="List canonical drug ingredients",
)
def list_ingredients(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[DrugIngredientRead]:
    """List canonical drug ingredients."""
    items, total = safety_service.list_ingredients(db, limit=limit, offset=offset)
    return PaginatedResponse[DrugIngredientRead](
        items=[DrugIngredientRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/ingredients/{ingredient_id}",
    response_model=DrugIngredientRead,
    summary="Get drug ingredient by ID",
)
def get_ingredient(
    ingredient_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> DrugIngredient:
    """Retrieve a drug ingredient."""
    return safety_service.get_ingredient(db, ingredient_id)


@router.post(
    "/ingredients",
    response_model=DrugIngredientRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a canonical drug ingredient (Admin only)",
)
def create_ingredient(
    payload: DrugIngredientCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> DrugIngredient:
    """Create a canonical drug ingredient."""
    return safety_service.create_ingredient(db, payload)


@router.patch(
    "/ingredients/{ingredient_id}",
    response_model=DrugIngredientRead,
    summary="Update a canonical drug ingredient (Admin only)",
)
def update_ingredient(
    ingredient_id: int,
    payload: DrugIngredientUpdate,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> DrugIngredient:
    """Update a canonical drug ingredient."""
    return safety_service.update_ingredient(db, ingredient_id, payload)


@router.delete(
    "/ingredients/{ingredient_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a canonical drug ingredient (Admin only)",
)
def delete_ingredient(
    ingredient_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> Response:
    """Delete a canonical drug ingredient."""
    safety_service.delete_ingredient(db, ingredient_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- DDI Rules ---


@router.get(
    "/ddi-rules",
    response_model=PaginatedResponse[DdiRuleRead],
    summary="List drug-drug interaction rules",
)
def list_ddi_rules(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    ingredient_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[DdiRuleRead]:
    """List DDI rules with optional ingredient filter."""
    items, total = safety_service.list_ddi_rules(
        db, limit=limit, offset=offset, ingredient_id=ingredient_id
    )
    return PaginatedResponse[DdiRuleRead](
        items=[DdiRuleRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/ddi-rules/{rule_id}",
    response_model=DdiRuleRead,
    summary="Get DDI rule by ID",
)
def get_ddi_rule(
    rule_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> DdiRule:
    """Retrieve a DDI rule."""
    return safety_service.get_ddi_rule(db, rule_id)


@router.post(
    "/ddi-rules",
    response_model=DdiRuleRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a DDI rule (Admin only)",
)
def create_ddi_rule(
    payload: DdiRuleCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> DdiRule:
    """Create a versioned DDI rule."""
    return safety_service.create_ddi_rule(db, payload)


@router.delete(
    "/ddi-rules/{rule_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a DDI rule (Admin only)",
)
def delete_ddi_rule(
    rule_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> Response:
    """Delete a DDI rule."""
    safety_service.delete_ddi_rule(db, rule_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Contraindication Rules ---


@router.get(
    "/contraindications",
    response_model=PaginatedResponse[ContraindicationRuleRead],
    summary="List contraindication rules",
)
def list_contraindications(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    ingredient_id: int | None = Query(default=None),
    rule_type: ContraRuleType | None = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> PaginatedResponse[ContraindicationRuleRead]:
    """List deterministic contraindication rules."""
    items, total = safety_service.list_contraindication_rules(
        db,
        limit=limit,
        offset=offset,
        ingredient_id=ingredient_id,
        rule_type=rule_type,
    )
    return PaginatedResponse[ContraindicationRuleRead](
        items=[ContraindicationRuleRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/contraindications/{contra_id}",
    response_model=ContraindicationRuleRead,
    summary="Get contraindication rule by ID",
)
def get_contraindication(
    contra_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_authenticated),
) -> ContraindicationRule:
    """Retrieve a contraindication rule."""
    return safety_service.get_contraindication_rule(db, contra_id)


@router.post(
    "/contraindications",
    response_model=ContraindicationRuleRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a contraindication rule (Admin only)",
)
def create_contraindication(
    payload: ContraindicationRuleCreate,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> ContraindicationRule:
    """Create a deterministic contraindication rule."""
    return safety_service.create_contraindication_rule(db, payload)


@router.delete(
    "/contraindications/{contra_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a contraindication rule (Admin only)",
)
def delete_contraindication(
    contra_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(require_admin),
) -> Response:
    """Delete a contraindication rule."""
    safety_service.delete_contraindication_rule(db, contra_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
