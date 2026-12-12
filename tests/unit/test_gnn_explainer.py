"""Unit tests for Phase 8 Branch B heterogeneous GNNExplainer and safety preservation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.branch_b_medication.config import GraphConfig, GraphSageBprConfig
from ml.branch_b_medication.graph_builder import (
    EDGE_DIAGNOSIS_MEDICATION,
    EDGE_PATIENT_DIAGNOSIS,
    EDGE_PATIENT_MEDICATION,
    build_branch_b_graphs,
)
from ml.branch_b_medication.graphsage_bpr import train_graphsage_bpr
from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener
from ml.explainability.config import GnnExplainerConfig
from ml.explainability.gnn_explainer import (
    explain_branch_b_test_cohort,
    explain_candidate_for_patient,
)


def test_gnn_explainer_relations_invariance_reproducibility_and_safety(tmp_path: Path) -> None:
    ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    tr_res = train_graphsage_bpr(
        ds,
        cfg=GraphSageBprConfig(hidden_dim=16, embedding_dim=16, epochs=12, random_seed=42),
        output_root=tmp_path / "branch_b",
    )

    model = tr_res["model"]
    e1 = explain_candidate_for_patient(
        model,
        diagnoses_icd=["4019", "42731"],
        historical_ingredient_ids=[1],
        diagnosis_vocab=ds.diagnosis_vocab,
        medication_vocab=ds.medication_vocab,
        medication_catalog=ds.medication_catalog,
        diag_med_edge_index=ds.diag_med_edge_index,
        target_ingredient_id=2,
        cfg=GnnExplainerConfig(epochs=25, random_seed=42),
    )
    e2 = explain_candidate_for_patient(
        model,
        diagnoses_icd=["4019", "42731"],
        historical_ingredient_ids=[1],
        diagnosis_vocab=ds.diagnosis_vocab,
        medication_vocab=ds.medication_vocab,
        medication_catalog=ds.medication_catalog,
        diag_med_edge_index=ds.diag_med_edge_index,
        target_ingredient_id=2,
        cfg=GnnExplainerConfig(epochs=25, random_seed=42),
    )

    assert e1["prediction_invariance_diff"] == 0.0
    assert e1["top_edge_deletion_abs_delta"] >= 0.0
    edge_types_seen = {tuple(item["edge_type"]) for item in e1["top_graph_relationships"]}
    assert EDGE_PATIENT_DIAGNOSIS in edge_types_seen or EDGE_DIAGNOSIS_MEDICATION in edge_types_seen
    assert len(e1["patient_feature_importances"]) == 4
    v1 = np.array([item["importance"] for item in e1["top_graph_relationships"]])
    v2 = np.array([item["importance"] for item in e2["top_graph_relationships"]])
    np.testing.assert_allclose(v1, v2, atol=1e-6)

    # Cohort explainer preserves safety verdicts and never overrides safety screening
    cohort_res = explain_branch_b_test_cohort(
        dataset=ds,
        checkpoint_path=Path(tr_res["checkpoint_path"]),
        output_dir=tmp_path / "gnn_out",
        cfg=GnnExplainerConfig(epochs=15, random_seed=42),
        max_patients=3,
    )
    assert cohort_res["prediction_invariance_max_diff"] == 0.0
    assert len(cohort_res["patient_explanations"]) == 3
    for item in cohort_res["patient_explanations"]:
        assert item["safety_decision_preserved"]["overridden_by_xai"] is False
        assert item["safety_decision_preserved"]["final_eligibility_decision"] in (
            "eligible",
            "flagged_excluded_severe",
            "flagged_caution",
            "unresolved",
        )
