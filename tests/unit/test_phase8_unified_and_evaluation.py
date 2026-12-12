"""Integration tests for Phase 8 unified patient XAI reports and evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.explainability.config import GnnExplainerConfig, IntegratedGradientsConfig, ShapConfig
from ml.explainability.unified_report import generate_unified_patient_reports
from ml.evaluation.evaluate_phase8 import evaluate_phase8_xai


@pytest.mark.skipif(
    not Path("ml_artifacts/branch_a/mortality/lightgbm/lightgbm_model.joblib").is_file()
    or not Path("ml_artifacts/branch_b/graphsage_bpr.pt").is_file(),
    reason="Trained Phase 6/7 synthetic artifacts required for unified integration test.",
)
def test_phase8_unified_reports_and_evaluation_isolated(tmp_path: Path) -> None:
    # Write into isolated tmp_path without altering committed Phase 8 outputs
    xai_out = tmp_path / "explainability"
    eval_out = tmp_path / "evaluations"

    unified = generate_unified_patient_reports(
        output_dir=xai_out / "patient_reports",
        shap_dir=xai_out / "shap",
        ig_dir=xai_out / "integrated_gradients",
        max_patients=1,
        gnn_cfg=GnnExplainerConfig(epochs=10, random_seed=42),
        ig_cfg=IntegratedGradientsConfig(n_steps=2, random_seed=42),
    )
    assert unified["report_count"] == 1
    assert Path(unified["index_json"]).is_file()

    rep = json.loads(Path(unified["report_files"][0]).read_text(encoding="utf-8"))
    # Strict separation: risk prediction explanations vs medication ranking explanations
    assert "risk_prediction_explanations" in rep
    assert "medication_ranking_explanations" in rep
    assert rep["patient_context"]["is_synthetic"] is True
    assert rep["medication_ranking_explanations"]["safety_override_permitted"] is False
    cand = rep["medication_ranking_explanations"]["candidate_explanations"][0]
    assert set(cand.keys()) == {"model_evidence", "safety_rules", "missing_information"}
    assert "Recommended Prescriptions" not in str(rep)
