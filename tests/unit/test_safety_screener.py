"""Unit tests for Phase 7 Branch B deterministic DDI & contraindication safety screener."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.database import Base
from backend.app.models.safety import ContraindicationRule, DdiRule, DrugIngredient
from ml.branch_b_medication.config import DDI_NOT_FOUND_DISCLAIMER
from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener


def _build_sqlite_orm_screener() -> SafetyScreener:
    """Create isolated SQLite DB using PostgreSQL `safety` ORM models via schema_translate_map."""
    engine = create_engine(
        "sqlite:///:memory:",
        execution_options={"schema_translate_map": {"safety": None, "ehr": None, "public": None}},
    )
    Base.metadata.create_all(bind=engine)
    session_local = sessionmaker(bind=engine)
    db: Session = session_local()
    try:
        ing_w = DrugIngredient(ingredient_id=1, name="synth_warfarin", drugbank_id="DB1", rxnorm_cui="RX1")
        ing_a = DrugIngredient(ingredient_id=2, name="synth_aspirin", drugbank_id="DB2", rxnorm_cui="RX2")
        ing_l = DrugIngredient(ingredient_id=4, name="synth_lisinopril", drugbank_id="DB4", rxnorm_cui="RX4")
        ing_m = DrugIngredient(ingredient_id=6, name="synth_metformin", drugbank_id="DB6", rxnorm_cui="RX6")
        db.add_all([ing_w, ing_a, ing_l, ing_m])
        db.flush()

        db.add(
            DdiRule(
                ingredient_a_id=1,
                ingredient_b_id=2,
                severity="major",
                description="ORM test major anticoagulation bleeding rule",
                source_version="TEST_ORM_V1",
            )
        )
        db.add_all(
            [
                ContraindicationRule(
                    ingredient_id=4,
                    rule_type="allergy",
                    condition_spec={"allergy_class": "ace_inhibitor"},
                    severity="contraindicated",
                    description="ORM test ACE-inhibitor allergy rule",
                ),
                ContraindicationRule(
                    ingredient_id=6,
                    rule_type="organ_function",
                    condition_spec={"creatinine_gt": 1.5},
                    severity="contraindicated",
                    description="ORM test renal impairment rule",
                ),
            ]
        )
        db.commit()
        return SafetyScreener.from_db_session(db)
    finally:
        db.close()


def test_orm_backed_ddi_pair_ordering_and_severe_exclusion() -> None:
    screener = _build_sqlite_orm_screener()
    assert screener.rule_source == "postgresql_safety_orm"

    # Candidate 2 with active 1 matches stored pair (1, 2)
    r_forward = screener.screen_candidate(
        candidate_ingredient_id=2,
        candidate_rank=1,
        model_score=999.0,  # High ML score must NEVER override safety
        patient_state=PatientClinicalState(active_ingredient_ids=[1], known_allergy_classes=[]),
    )
    # Candidate 1 with active 2 matches symmetrically regardless of ordering
    r_reverse = screener.screen_candidate(
        candidate_ingredient_id=1,
        candidate_rank=1,
        model_score=999.0,
        patient_state=PatientClinicalState(active_ingredient_ids=[2], known_allergy_classes=[]),
    )
    assert r_forward["ddi_status"] == "flagged"
    assert r_reverse["ddi_status"] == "flagged"
    assert r_forward["severity"] == "major"
    assert r_forward["is_eligible"] is False
    assert r_forward["final_eligibility_decision"] == "flagged_excluded_severe"


def test_allergy_organ_function_unresolved_and_not_found_with_csv_screener() -> None:
    screener = SafetyScreener.from_synthetic_reference_csvs()

    # 1. Allergy contraindication flagged
    allergy_res = screener.screen_candidate(
        candidate_ingredient_id=4,
        candidate_rank=1,
        model_score=100.0,
        patient_state=PatientClinicalState(active_ingredient_ids=[], known_allergy_classes=["ace_inhibitor"]),
    )
    assert allergy_res["contraindication_status"] == "flagged"
    assert allergy_res["allergy_status"] == "flagged"
    assert len(allergy_res["allergy_details"]) == 1
    assert allergy_res["severity"] == "contraindicated"
    assert allergy_res["is_eligible"] is False

    # 2. Renal impairment contraindication flagged (creatinine > 1.5)
    renal_res = screener.screen_candidate(
        candidate_ingredient_id=6,
        candidate_rank=1,
        model_score=100.0,
        patient_state=PatientClinicalState(
            active_ingredient_ids=[],
            known_allergy_classes=[],
            labs={"creatinine": 2.2},
        ),
    )
    assert renal_res["contraindication_status"] == "flagged"
    assert renal_res["allergy_status"] == "not_found"
    assert len(renal_res["contraindication_details"]) == 1
    assert renal_res["severity"] == "contraindicated"
    assert renal_res["is_eligible"] is False
    assert len(renal_res["rule_source_versions"]) >= 1
    assert len(renal_res["patient_specific_safety_factors"]) >= 3

    # 3. Missing required clinical info returns unresolved and is NEVER eligible
    unres = screener.screen_candidate(
        candidate_ingredient_id=6,
        candidate_rank=1,
        model_score=100.0,
        patient_state=PatientClinicalState(active_ingredient_ids=[], known_allergy_classes=[], labs={}),
    )
    assert unres["contraindication_status"] == "unresolved"
    assert unres["is_eligible"] is False
    assert len(unres["missing_clinical_information"]) > 0

    # 4. Missing reference rule returns not_found + exact disclaimer
    nf = screener.screen_candidate(
        candidate_ingredient_id=7,  # contrast agent with active aspirin (no DDI rule between 7 and 2)
        candidate_rank=1,
        model_score=0.5,
        patient_state=PatientClinicalState(active_ingredient_ids=[2], known_allergy_classes=[]),
    )
    assert nf["ddi_status"] == "not_found"
    assert nf["contraindication_status"] == "not_found"
    assert nf["allergy_status"] == "not_found"
    assert nf["ddi_disclaimer"] == DDI_NOT_FOUND_DISCLAIMER
    assert nf["is_eligible"] is True

    # 5. Missing patient allergy history reports allergy_status = unresolved
    missing_allergy = screener.screen_candidate(
        candidate_ingredient_id=7,
        candidate_rank=1,
        model_score=0.5,
        patient_state=PatientClinicalState(active_ingredient_ids=[2], known_allergy_classes=None),
    )
    assert missing_allergy["allergy_status"] == "unresolved"
