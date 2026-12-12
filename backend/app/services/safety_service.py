"""Service layer for safety.drug_ingredients, ddi_rules, and contraindication_rules."""

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models.safety import ContraindicationRule, DdiRule, DrugIngredient
from ..schemas.safety import (
    ContraindicationRuleCreate,
    DdiRuleCreate,
    DrugIngredientCreate,
    DrugIngredientUpdate,
)
from .exceptions import ConflictError, NotFoundError


# --- Drug Ingredients ---


def list_ingredients(
    db: Session, limit: int = 50, offset: int = 0
) -> tuple[list[DrugIngredient], int]:
    """List canonical drug ingredients."""
    total = int(
        db.execute(select(func.count()).select_from(DrugIngredient)).scalar_one()
    )
    items = list(
        db.execute(
            select(DrugIngredient)
            .order_by(DrugIngredient.ingredient_id.asc())
            .limit(limit)
            .offset(offset)
        ).scalars()
    )
    return items, total


def get_ingredient(db: Session, ingredient_id: int) -> DrugIngredient:
    """Retrieve a drug ingredient by ID."""
    record = db.get(DrugIngredient, ingredient_id)
    if record is None:
        raise NotFoundError(f"DrugIngredient {ingredient_id} not found.")
    return record


def create_ingredient(db: Session, payload: DrugIngredientCreate) -> DrugIngredient:
    """Create a canonical drug ingredient."""
    record = DrugIngredient(
        drugbank_id=payload.drugbank_id,
        rxnorm_cui=payload.rxnorm_cui,
        name=payload.name,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Drug ingredient with matching name, drugbank_id, or rxnorm_cui already exists."
        ) from exc
    db.refresh(record)
    return record


def update_ingredient(
    db: Session, ingredient_id: int, payload: DrugIngredientUpdate
) -> DrugIngredient:
    """Update a canonical drug ingredient."""
    record = get_ingredient(db, ingredient_id)
    if "drugbank_id" in payload.model_fields_set:
        record.drugbank_id = payload.drugbank_id
    if "rxnorm_cui" in payload.model_fields_set:
        record.rxnorm_cui = payload.rxnorm_cui
    if payload.name is not None:
        record.name = payload.name
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Drug ingredient with matching name, drugbank_id, or rxnorm_cui already exists."
        ) from exc
    db.refresh(record)
    return record


def delete_ingredient(db: Session, ingredient_id: int) -> None:
    """Delete a drug ingredient if not referenced by DDI rules."""
    record = get_ingredient(db, ingredient_id)
    db.delete(record)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "Cannot delete drug ingredient while referenced by existing DDI rules."
        ) from exc


# --- DDI Rules ---


def list_ddi_rules(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    ingredient_id: int | None = None,
) -> tuple[list[DdiRule], int]:
    """List DDI rules optionally matching either ingredient in the pair."""
    stmt = select(DdiRule)
    count_stmt = select(func.count()).select_from(DdiRule)

    if ingredient_id is not None:
        cond = or_(
            DdiRule.ingredient_a_id == ingredient_id,
            DdiRule.ingredient_b_id == ingredient_id,
        )
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(DdiRule.rule_id.asc()).limit(limit).offset(offset)
        ).scalars()
    )
    return items, total


def get_ddi_rule(db: Session, rule_id: int) -> DdiRule:
    """Retrieve a DDI rule by ID."""
    record = db.get(DdiRule, rule_id)
    if record is None:
        raise NotFoundError(f"DdiRule {rule_id} not found.")
    return record


def create_ddi_rule(db: Session, payload: DdiRuleCreate) -> DdiRule:
    """Create a DDI rule after validating both drug ingredients exist."""
    get_ingredient(db, payload.ingredient_a_id)
    get_ingredient(db, payload.ingredient_b_id)

    record = DdiRule(
        ingredient_a_id=payload.ingredient_a_id,
        ingredient_b_id=payload.ingredient_b_id,
        severity=payload.severity,
        description=payload.description,
        source_version=payload.source_version,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "DDI rule for this ingredient pair and source_version already exists."
        ) from exc
    db.refresh(record)
    return record


def delete_ddi_rule(db: Session, rule_id: int) -> None:
    """Delete a DDI rule."""
    record = get_ddi_rule(db, rule_id)
    db.delete(record)
    db.commit()


# --- Contraindication Rules ---


def list_contraindication_rules(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    ingredient_id: int | None = None,
    rule_type: str | None = None,
) -> tuple[list[ContraindicationRule], int]:
    """List contraindication rules with optional ingredient and rule_type filters."""
    stmt = select(ContraindicationRule)
    count_stmt = select(func.count()).select_from(ContraindicationRule)

    if ingredient_id is not None:
        stmt = stmt.where(ContraindicationRule.ingredient_id == ingredient_id)
        count_stmt = count_stmt.where(
            ContraindicationRule.ingredient_id == ingredient_id
        )
    if rule_type is not None:
        stmt = stmt.where(ContraindicationRule.rule_type == rule_type)
        count_stmt = count_stmt.where(ContraindicationRule.rule_type == rule_type)

    total = int(db.execute(count_stmt).scalar_one())
    items = list(
        db.execute(
            stmt.order_by(ContraindicationRule.contra_id.asc())
            .limit(limit)
            .offset(offset)
        ).scalars()
    )
    return items, total


def get_contraindication_rule(db: Session, contra_id: int) -> ContraindicationRule:
    """Retrieve a contraindication rule by ID."""
    record = db.get(ContraindicationRule, contra_id)
    if record is None:
        raise NotFoundError(f"ContraindicationRule {contra_id} not found.")
    return record


def create_contraindication_rule(
    db: Session, payload: ContraindicationRuleCreate
) -> ContraindicationRule:
    """Create a contraindication rule after verifying ingredient exists."""
    get_ingredient(db, payload.ingredient_id)
    record = ContraindicationRule(
        ingredient_id=payload.ingredient_id,
        rule_type=payload.rule_type,
        condition_spec=payload.condition_spec,
        severity=payload.severity,
        description=payload.description,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def delete_contraindication_rule(db: Session, contra_id: int) -> None:
    """Delete a contraindication rule."""
    record = get_contraindication_rule(db, contra_id)
    db.delete(record)
    db.commit()
