"""Unit tests for Phase 7 Branch B medication ranking & safety evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from ml.branch_b_medication.config import GraphConfig, GraphSageBprConfig
from ml.branch_b_medication.graph_builder import build_branch_b_graphs
from ml.branch_b_medication.graphsage_bpr import train_graphsage_bpr
from ml.branch_b_medication.safety_screener import SafetyScreener
from ml.evaluation.evaluate_meds import compute_ranking_metrics_for_lists, evaluate_branch_b


def test_ranking_metrics_math_and_ddi_rate_denominators() -> None:
    screener = SafetyScreener.from_synthetic_reference_csvs()
    # Active ingredient 1 (warfarin); ranked predicts 2 (major DDI with 1), 7 (hit), 4, 5, 8
    metrics = compute_ranking_metrics_for_lists(
        ranked_ingredient_ids_per_patient=[[2, 7, 4, 5, 8]],
        target_ingredient_ids_per_patient=[{7}],
        active_ingredient_ids_per_patient=[[1]],
        screener=screener,
        k=5,
    )
    assert metrics["evaluated_admissions"] == 1
    assert metrics["precision_at_5"] == 0.2
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["ddi_vs_active_counts"] == {"flagged_candidates": 1, "total_returned_candidates": 5}
    assert metrics["ddi_rate_vs_active"] == 0.2


def test_evaluate_branch_b_writes_all_required_reports(tmp_path: Path) -> None:
    ds = build_branch_b_graphs(cfg=GraphConfig(task_name="readmission_30d", data_source="synthetic"))
    train_res = train_graphsage_bpr(
        ds,
        cfg=GraphSageBprConfig(hidden_dim=16, embedding_dim=16, epochs=10, random_seed=42),
        output_root=tmp_path / "artifacts",
    )
    eval_dir = tmp_path / "eval"
    summary = evaluate_branch_b(
        dataset=ds,
        checkpoint_path=Path(train_res["checkpoint_path"]),
        eval_dir=eval_dir,
    )

    assert summary["is_synthetic"] is True
    assert summary["is_synthetic_rules"] is True
    assert summary["seeded_safety_accuracy"] == 1.0

    for fname in (
        "medication_ranking_metrics.json",
        "safety_screening_results.json",
        "evaluation_summary.json",
        "branch_b_run_report.json",
    ):
        fpath = eval_dir / fname
        assert fpath.is_file()
        parsed = json.loads(fpath.read_text(encoding="utf-8"))
        assert parsed["is_synthetic"] is True
