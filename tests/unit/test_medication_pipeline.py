"""Integration tests for Phase 7 Branch B end-to-end medication candidate pipeline."""

from __future__ import annotations

from pathlib import Path

from ml.branch_b_medication.config import CANDIDATE_OUTPUT_LABEL, GraphConfig, GraphSageBprConfig
from ml.branch_b_medication.graph_builder import build_branch_b_graphs
from ml.branch_b_medication.graphsage_bpr import train_graphsage_bpr
from ml.branch_b_medication.pipeline import MedicationRecommendationPipeline
from ml.branch_b_medication.safety_screener import PatientClinicalState


def test_end_to_end_pipeline_unseen_patient_safety_enforced(tmp_path: Path) -> None:
    ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    train_res = train_graphsage_bpr(
        ds,
        cfg=GraphSageBprConfig(hidden_dim=16, embedding_dim=16, epochs=10, random_seed=42),
        output_root=tmp_path,
    )

    pipeline = MedicationRecommendationPipeline(checkpoint_path=Path(train_res["checkpoint_path"]))
    # Active ingredient 1 (synth_warfarin) has major DDIs with 2 (aspirin) & 3 (amiodarone);
    # INR 4.5 also triggers warfarin contraindication; CKD 5859 triggers ibuprofen contraindication.
    state = PatientClinicalState(
        active_ingredient_ids=[1],
        known_allergy_classes=["ace_inhibitor"],
        diagnoses_icd=["42731", "5859"],
        labs={"inr": 4.5, "creatinine": 2.0},
        candidate_dose_mg=500.0,
        candidate_route="PO",
    )
    result = pipeline.recommend_candidates(
        diagnoses_icd=["42731", "5859"],
        historical_ingredient_ids=[1],
        patient_state=state,
        patient_age=72.0,
        gender="M",
        top_k=8,
    )

    assert result["output_label"] == CANDIDATE_OUTPUT_LABEL
    assert "Recommended Prescriptions" not in str(result)
    assert result["is_synthetic"] is True
    assert result["is_synthetic_rules"] is True
    assert result["inductive_retraining_required"] is False

    # Flagged/unsafe ingredients (e.g. aspirin=2, amiodarone=3, warfarin=1, lisinopril=4, metformin=6, ibuprofen=8)
    # must NEVER appear in eligible_candidates.
    eligible_ids = {c["candidate_ingredient_id"] for c in result["eligible_candidates"]}
    flagged_ids = {c["candidate_ingredient_id"] for c in result["flagged_candidates"]}
    assert {1, 2, 3, 4, 6, 8}.isdisjoint(eligible_ids)
    assert len(flagged_ids & {1, 2, 3, 4, 6, 8}) >= 4
    for c in result["eligible_candidates"]:
        assert c["ddi_status"] == "not_found"
        assert c["contraindication_status"] == "not_found"
