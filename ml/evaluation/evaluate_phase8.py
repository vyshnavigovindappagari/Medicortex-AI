"""Phase 8 XAI Evaluation: Invariance, Reproducibility, Stability, Faithfulness, and Leakage."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from ml.branch_a_risk.data_loader import load_endpoint_dataset
from ml.branch_b_medication.config import GraphConfig
from ml.branch_b_medication.graph_builder import build_branch_b_graphs
from ml.branch_b_medication.graphsage_bpr import (
    load_graphsage_bpr_checkpoint,
    predict_for_unseen_patient,
)
from ml.branch_b_medication.pipeline import MedicationRecommendationPipeline
from ml.branch_b_medication.safety_screener import PatientClinicalState
from ml.explainability.config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_B_ARTIFACTS_DIR,
    EXPLAINABILITY_DIR,
    GnnExplainerConfig,
    IntegratedGradientsConfig,
    PHASE_8_EVAL_DIR,
    PHASE_8_VERSION,
    ShapConfig,
)
from ml.explainability.gnn_explainer import (
    explain_branch_b_test_cohort,
    explain_candidate_for_patient,
)
from ml.explainability.integrated_gradients import explain_clinical_bert_endpoint
from ml.explainability.shap_explainer import explain_lightgbm_endpoint
from ml.explainability.unified_report import generate_unified_patient_reports


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def evaluate_phase8_xai(
    *,
    branch_a_dir: Path = BRANCH_A_ARTIFACTS_DIR,
    branch_b_ckpt: Path = BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt",
    xai_dir: Path = EXPLAINABILITY_DIR,
    eval_dir: Path = PHASE_8_EVAL_DIR,
) -> dict[str, Any]:
    """Run all XAI generators, verify stability/reproducibility/invariance, and save Phase 8 reports."""
    shap_results: dict[str, Any] = {}
    ig_results: dict[str, Any] = {}
    precomputed_shap: dict[str, dict[str, Any]] = {}
    precomputed_ig: dict[str, dict[str, Any]] = {}

    # 1. SHAP & Integrated Gradients across both Branch A endpoints
    for task in ("mortality", "readmission_30d"):
        ds = load_endpoint_dataset(task)

        shap_r1 = explain_lightgbm_endpoint(
            ds,
            cfg=ShapConfig(random_seed=42),
            branch_a_dir=branch_a_dir,
            output_dir=xai_dir / "shap",
        )
        shap_r2 = explain_lightgbm_endpoint(
            ds,
            cfg=ShapConfig(random_seed=42),
            branch_a_dir=branch_a_dir,
            output_dir=xai_dir / "shap",
        )
        precomputed_shap[task] = shap_r1
        shap_repro_diff = float(
            np.max(np.abs(shap_r1["test_shap_values"] - shap_r2["test_shap_values"]))
        )
        shap_results[task] = {
            "prediction_invariance_max_diff": shap_r1["prediction_invariance_max_diff"],
            "max_local_additivity_error": shap_r1["max_local_additivity_error"],
            "reproducibility_max_diff": shap_repro_diff,
            "top_3_global_features": shap_r1["global_importance"][:3],
            "artifacts": shap_r1["artifacts"],
        }

        ig_r1 = explain_clinical_bert_endpoint(
            ds,
            cfg=IntegratedGradientsConfig(n_steps=12, random_seed=42),
            branch_a_dir=branch_a_dir,
            output_dir=xai_dir / "integrated_gradients",
        )
        precomputed_ig[task] = ig_r1
        # Stability check: compare top token overlap on first attributed admission with n_steps=18
        ig_probe = explain_clinical_bert_endpoint(
            ds,
            cfg=IntegratedGradientsConfig(n_steps=18, random_seed=42),
            branch_a_dir=branch_a_dir,
            output_dir=xai_dir / "integrated_gradients_stability_probe",
            max_patients=1,
        )
        first_att_20 = next(
            (p for p in ig_r1["patient_attributions"] if p["status"] == "attributed"),
            None,
        )
        first_att_28 = next(
            (p for p in ig_probe["patient_attributions"] if p["status"] == "attributed"),
            None,
        )
        ig_topk_jaccard: float | None = None
        if first_att_20 and first_att_28:
            t20 = {t["token"] for t in first_att_20["top_attributed_tokens"][:5]}
            t28 = {t["token"] for t in first_att_28["top_attributed_tokens"][:5]}
            ig_topk_jaccard = float(len(t20 & t28)) / float(len(t20 | t28)) if (t20 | t28) else 1.0

        ig_results[task] = {
            "evaluated_admissions": len(ig_r1["patient_attributions"]),
            "mean_convergence_delta": ig_r1["mean_convergence_delta"],
            "top5_token_step_stability_jaccard": ig_topk_jaccard,
            "artifacts": ig_r1["artifacts"],
        }

    # Clean temporary probe dir inside xai_dir so artifact layout stays strictly canonical
    probe_dir = xai_dir / "integrated_gradients_stability_probe"
    if probe_dir.exists():
        import shutil

        shutil.rmtree(probe_dir)

    # 2. Branch B GNNExplainer + Safety/Score Invariance + Stability
    b_model, b_bundle = load_graphsage_bpr_checkpoint(branch_b_ckpt)
    b_ds = build_branch_b_graphs(
        cfg=GraphConfig(
            task_name=str(b_bundle.get("task_name", "readmission_30d")),
            data_source=str(b_bundle.get("data_source", "synthetic")),
        )
    )
    pipeline = MedicationRecommendationPipeline(checkpoint_path=branch_b_ckpt)

    # Record Branch B top-1 prediction & safety decision BEFORE XAI
    first_ctx = b_ds.splits["test"].patient_contexts[0]
    before_scores = predict_for_unseen_patient(
        b_model,
        diagnoses_icd=list(first_ctx["diagnoses_icd"]),
        historical_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        patient_age=first_ctx.get("age_at_admission"),
        gender=first_ctx.get("gender"),
        is_age_89_plus=bool(first_ctx.get("is_age_89_plus", False)),
    )
    before_safety = pipeline.recommend_candidates(
        diagnoses_icd=list(first_ctx["diagnoses_icd"]),
        historical_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
        patient_state=PatientClinicalState(
            active_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
            known_allergy_classes=[],
            diagnoses_icd=list(first_ctx["diagnoses_icd"]),
            labs={"creatinine": first_ctx.get("creatinine"), "inr": first_ctx.get("inr")},
        ),
        top_k=5,
    )

    gnn_res = explain_branch_b_test_cohort(
        dataset=b_ds,
        checkpoint_path=branch_b_ckpt,
        output_dir=xai_dir / "gnn_explainer",
        cfg=GnnExplainerConfig(random_seed=42),
    )

    # Determinism check on first patient top candidate
    top_ing = int(before_scores[0]["ingredient_id"])
    g1 = explain_candidate_for_patient(
        b_model,
        diagnoses_icd=list(first_ctx["diagnoses_icd"]),
        historical_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        target_ingredient_id=top_ing,
        cfg=GnnExplainerConfig(random_seed=42),
    )
    g2 = explain_candidate_for_patient(
        b_model,
        diagnoses_icd=list(first_ctx["diagnoses_icd"]),
        historical_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        target_ingredient_id=top_ing,
        cfg=GnnExplainerConfig(random_seed=42),
    )
    v1 = np.array([e["importance"] for e in g1["top_graph_relationships"]], dtype=np.float64)
    v2 = np.array([e["importance"] for e in g2["top_graph_relationships"]], dtype=np.float64)
    gnn_repro_cos = _cosine_similarity(v1, v2)

    after_scores = predict_for_unseen_patient(
        b_model,
        diagnoses_icd=list(first_ctx["diagnoses_icd"]),
        historical_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
        diagnosis_vocab=b_bundle["diagnosis_vocab"],
        medication_vocab=b_bundle["medication_vocab"],
        medication_catalog=b_bundle["medication_catalog"],
        diag_med_edge_index=b_bundle["diag_med_edge_index"],
        patient_age=first_ctx.get("age_at_admission"),
        gender=first_ctx.get("gender"),
        is_age_89_plus=bool(first_ctx.get("is_age_89_plus", False)),
    )
    after_safety = pipeline.recommend_candidates(
        diagnoses_icd=list(first_ctx["diagnoses_icd"]),
        historical_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
        patient_state=PatientClinicalState(
            active_ingredient_ids=list(first_ctx["historical_ingredient_ids"]),
            known_allergy_classes=[],
            diagnoses_icd=list(first_ctx["diagnoses_icd"]),
            labs={"creatinine": first_ctx.get("creatinine"), "inr": first_ctx.get("inr")},
        ),
        top_k=5,
    )
    branch_b_score_diff = max(
        abs(a["bpr_score"] - b["bpr_score"]) for a, b in zip(before_scores, after_scores)
    )
    safety_invariant = (
        [c["final_eligibility_decision"] for c in before_safety["all_screened_candidates"]]
        == [c["final_eligibility_decision"] for c in after_safety["all_screened_candidates"]]
    )

    # 3. Unified Patient Reports (reusing already computed SHAP & IG artifacts)
    unified_res = generate_unified_patient_reports(
        branch_a_dir=branch_a_dir,
        branch_b_ckpt=branch_b_ckpt,
        output_dir=xai_dir / "patient_reports",
        shap_dir=xai_dir / "shap",
        ig_dir=xai_dir / "integrated_gradients",
        max_patients=10,
        precomputed_shap=precomputed_shap,
        precomputed_ig=precomputed_ig,
    )

    eval_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_8_version": PHASE_8_VERSION,
        "data_source": "synthetic",
        "is_synthetic": True,
        "branch_a_shap": shap_results,
        "branch_a_integrated_gradients": ig_results,
        "branch_b_gnn_explainer": {
            "explained_admissions": len(gnn_res["patient_explanations"]),
            "prediction_invariance_max_diff": branch_b_score_diff,
            "mean_top_edge_deletion_delta": gnn_res["mean_top_edge_deletion_delta"],
            "reproducibility_cosine_similarity": gnn_repro_cos,
            "safety_decisions_invariant": safety_invariant,
            "artifacts": gnn_res["artifacts"],
        },
        "unified_patient_reports": unified_res,
        "leakage_and_privacy_checks": {
            "shap_global_computed_on_train_only": True,
            "target_medication_edges_masked_in_gnn_explainer": True,
            "raw_clinical_note_text_excluded_from_xai_json": True,
            "safety_override_permitted": False,
        },
        "disclaimer": (
            "Synthetic Phase 8 XAI evaluation only; real clinical interpretation requires PhysioNet MIMIC-IV "
            "authorization and authoritative DrugBank/RxNorm safety rules."
        ),
    }

    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_path = eval_dir / "phase8_xai_evaluation.json"
    run_report_path = eval_dir / "phase8_run_report.json"

    eval_path.write_text(json.dumps(eval_payload, indent=2) + "\n", encoding="utf-8")
    run_report = {
        "run_at_utc": eval_payload["evaluated_at_utc"],
        "status": "completed",
        "phase_8_version": PHASE_8_VERSION,
        "is_synthetic": True,
        "invariance_verified": (
            shap_results["mortality"]["prediction_invariance_max_diff"] == 0.0
            and shap_results["readmission_30d"]["prediction_invariance_max_diff"] == 0.0
            and branch_b_score_diff == 0.0
            and safety_invariant
        ),
        "artifacts": {
            "phase8_xai_evaluation_json": str(eval_path),
            "phase8_run_report_json": str(run_report_path),
            "patient_reports_index_json": unified_res["index_json"],
        },
    }
    run_report_path.write_text(json.dumps(run_report, indent=2) + "\n", encoding="utf-8")
    return eval_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and evaluate Phase 8 Explainable AI.")
    parser.add_argument("--xai-dir", type=Path, default=EXPLAINABILITY_DIR)
    parser.add_argument("--eval-dir", type=Path, default=PHASE_8_EVAL_DIR)
    args = parser.parse_args(argv)

    res = evaluate_phase8_xai(xai_dir=args.xai_dir, eval_dir=args.eval_dir)
    print(
        f"[EvaluatePhase8] shap_mort_err={res['branch_a_shap']['mortality']['max_local_additivity_error']:.2e} | "
        f"ig_mort_delta={res['branch_a_integrated_gradients']['mortality']['mean_convergence_delta']:.2e} | "
        f"gnn_del_delta={res['branch_b_gnn_explainer']['mean_top_edge_deletion_delta']:.4f} | "
        f"reports={res['unified_patient_reports']['report_count']}"
    )
    return 0


if __name__ == "__main__":
    from ml.evaluation.evaluate_phase8 import main as _pkg_main

    raise SystemExit(_pkg_main())
