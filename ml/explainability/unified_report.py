"""Unified Patient-Level XAI Report combining Branch A Risk and Branch B Medication Explanations.

Strictly separates clinical risk prediction explanations from medication candidate
ranking explanations, and isolates ML evidence from deterministic safety rules and
missing clinical information.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from ml.branch_a_risk.config import ENDPOINTS
from ml.branch_a_risk.data_loader import load_endpoint_dataset
from ml.branch_a_risk.inference import BranchARiskPredictor
from ml.branch_b_medication.config import CANDIDATE_OUTPUT_LABEL, GraphConfig
from ml.branch_b_medication.graph_builder import build_branch_b_graphs
from ml.branch_b_medication.graphsage_bpr import load_graphsage_bpr_checkpoint
from ml.branch_b_medication.pipeline import MedicationRecommendationPipeline
from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener

from .config import (
    BRANCH_A_ARTIFACTS_DIR,
    BRANCH_B_ARTIFACTS_DIR,
    GnnExplainerConfig,
    IG_DIR,
    IntegratedGradientsConfig,
    PATIENT_REPORTS_DIR,
    PHASE_8_VERSION,
    SHAP_DIR,
    ShapConfig,
)
from .gnn_explainer import explain_candidate_for_patient
from .integrated_gradients import explain_clinical_bert_endpoint
from .narrative import build_late_fusion_explanation, build_unified_xai_narrative
from .shap_explainer import explain_lightgbm_endpoint


def generate_unified_patient_reports(
    *,
    branch_a_dir: Path = BRANCH_A_ARTIFACTS_DIR,
    branch_b_ckpt: Path = BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt",
    output_dir: Path = PATIENT_REPORTS_DIR,
    shap_dir: Path = SHAP_DIR,
    ig_dir: Path = IG_DIR,
    max_patients: int = 5,
    shap_cfg: ShapConfig | None = None,
    ig_cfg: IntegratedGradientsConfig | None = None,
    gnn_cfg: GnnExplainerConfig | None = None,
    safety_screener: SafetyScreener | None = None,
    precomputed_shap: dict[str, dict[str, Any]] | None = None,
    precomputed_ig: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build patient-level unified explanation reports for held-out test patients."""
    ds_mort = load_endpoint_dataset("mortality")
    ds_readm = load_endpoint_dataset("readmission_30d")

    # Load Branch B contexts first so standalone runs only compute IG for selected patients
    b_model, b_bundle = load_graphsage_bpr_checkpoint(branch_b_ckpt)
    b_ds = build_branch_b_graphs(
        cfg=GraphConfig(
            task_name=str(b_bundle.get("task_name", "readmission_30d")),
            data_source=str(b_bundle.get("data_source", "synthetic")),
        )
    )
    selected_contexts = b_ds.splits["test"].patient_contexts[:max_patients]
    selected_hadms = {int(c["hadm_id"]) for c in selected_contexts}

    shap_mort = (
        precomputed_shap["mortality"]
        if precomputed_shap and "mortality" in precomputed_shap
        else explain_lightgbm_endpoint(ds_mort, cfg=shap_cfg, branch_a_dir=branch_a_dir, output_dir=shap_dir)
    )
    shap_readm = (
        precomputed_shap["readmission_30d"]
        if precomputed_shap and "readmission_30d" in precomputed_shap
        else explain_lightgbm_endpoint(ds_readm, cfg=shap_cfg, branch_a_dir=branch_a_dir, output_dir=shap_dir)
    )
    ig_mort = (
        precomputed_ig["mortality"]
        if precomputed_ig and "mortality" in precomputed_ig
        else explain_clinical_bert_endpoint(
            ds_mort,
            cfg=ig_cfg,
            branch_a_dir=branch_a_dir,
            output_dir=ig_dir,
            hadm_ids_filter=selected_hadms,
        )
    )
    ig_readm = (
        precomputed_ig["readmission_30d"]
        if precomputed_ig and "readmission_30d" in precomputed_ig
        else explain_clinical_bert_endpoint(
            ds_readm,
            cfg=ig_cfg,
            branch_a_dir=branch_a_dir,
            output_dir=ig_dir,
            hadm_ids_filter=selected_hadms,
        )
    )

    pred_mort = BranchARiskPredictor("mortality", artifacts_root=branch_a_dir, load_bert=True)
    pred_readm = BranchARiskPredictor("readmission_30d", artifacts_root=branch_a_dir, load_bert=True)

    # Compute calibrated Branch A test probabilities cleanly for alignment
    def _build_branch_a_lookup(ds, predictor, shap_res, ig_res) -> dict[int, dict[str, Any]]:
        notes_by_hadm: dict[int, str] = {}
        for row in ds.test.cleaned_notes.itertuples(index=False):
            hid = int(row.hadm_id)
            notes_by_hadm[hid] = (notes_by_hadm.get(hid, "") + " " + str(row.cleaned_text)).strip()
        ordered_notes = [notes_by_hadm.get(int(h), None) for h in ds.test.hadm_ids]
        preds = predictor.predict(ds.test.x_s, ordered_notes)
        shap_by_hadm = {int(x["hadm_id"]): x for x in shap_res["patient_explanations"]}
        ig_by_hadm = {int(x["hadm_id"]): x for x in ig_res["patient_attributions"]}

        out: dict[int, dict[str, Any]] = {}
        for idx, hid_raw in enumerate(ds.test.hadm_ids):
            hid = int(hid_raw)
            ig_entry = ig_by_hadm.get(hid, {"top_attributed_tokens": [], "status": "not_selected"})
            out[hid] = {
                "subject_id": int(ds.test.subject_ids[idx]),
                "hadm_id": hid,
                "predictions": {
                    "lightgbm_p_gbm": float(preds["p_gbm"][idx]),
                    "late_fusion_raw_prob": float(preds["raw_prob"][idx]),
                    "calibrated_risk_probability": float(preds["p_hat"][idx]),
                    "calibration_status": "experimental_small_sample",
                },
                "late_fusion_explanation": build_late_fusion_explanation(
                    endpoint=ds.task_name,
                    p_gbm=float(preds["p_gbm"][idx]),
                    p_text=(
                        float(ig_entry["predicted_prob"])
                        if ig_entry.get("status") == "attributed"
                        else None
                    ),
                    late_fusion_raw_prob=float(preds["raw_prob"][idx]),
                    calibrated_probability=float(preds["p_hat"][idx]),
                    calibration_method="post_hoc_calibrator",
                    calibration_status="experimental_small_sample",
                    missing_note_fallback_used=ig_entry.get("status") != "attributed",
                ),
                "model_evidence": {
                    "structured_shap": shap_by_hadm[hid]["top_contributing_features"],
                    "shap_base_value": shap_by_hadm[hid]["shap_base_value"],
                    "shap_narrative": shap_by_hadm[hid].get("narrative"),
                    "clinical_note_integrated_gradients": ig_entry["top_attributed_tokens"],
                    "note_attribution_status": ig_entry["status"],
                    "ig_narrative": ig_entry.get("narrative"),
                },
            }
        return out

    mort_by_hadm = _build_branch_a_lookup(ds_mort, pred_mort, shap_mort, ig_mort)
    readm_by_hadm = _build_branch_a_lookup(ds_readm, pred_readm, shap_readm, ig_readm)

    screener = (
        safety_screener
        if safety_screener is not None
        else SafetyScreener.from_synthetic_reference_csvs()
    )
    pipeline = MedicationRecommendationPipeline(checkpoint_path=branch_b_ckpt, safety_screener=screener)

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    report_summaries: list[dict[str, Any]] = []
    for ctx in selected_contexts:
        sid = int(ctx["subject_id"])
        hid = int(ctx["hadm_id"])
        hist_ings = [int(x) for x in ctx["historical_ingredient_ids"]]
        diags = list(ctx["diagnoses_icd"])

        state = PatientClinicalState(
            active_ingredient_ids=hist_ings,
            known_allergy_classes=[],
            diagnoses_icd=diags,
            labs={"creatinine": ctx.get("creatinine"), "inr": ctx.get("inr")},
            candidate_dose_mg=None,
            candidate_route=ctx["observed_routes"][0] if ctx.get("observed_routes") else None,
        )
        med_rec = pipeline.recommend_candidates(
            diagnoses_icd=diags,
            historical_ingredient_ids=hist_ings,
            patient_state=state,
            patient_age=ctx.get("age_at_admission"),
            gender=ctx.get("gender"),
            is_age_89_plus=bool(ctx.get("is_age_89_plus", False)),
            top_k=5,
        )

        # GraphSAGE+BPR explanation on top-1 and top-eligible (if any) without altering safety
        candidates_to_explain = []
        if med_rec["all_screened_candidates"]:
            candidates_to_explain.append(med_rec["all_screened_candidates"][0])
        if med_rec["eligible_candidates"]:
            first_elig = med_rec["eligible_candidates"][0]
            if (
                not candidates_to_explain
                or first_elig["candidate_ingredient_id"]
                != candidates_to_explain[0]["candidate_ingredient_id"]
            ):
                candidates_to_explain.append(first_elig)

        graph_explanations: list[dict[str, Any]] = []
        for cand in candidates_to_explain:
            exp = explain_candidate_for_patient(
                b_model,
                diagnoses_icd=diags,
                historical_ingredient_ids=hist_ings,
                diagnosis_vocab=b_bundle["diagnosis_vocab"],
                medication_vocab=b_bundle["medication_vocab"],
                medication_catalog=b_bundle["medication_catalog"],
                diag_med_edge_index=b_bundle["diag_med_edge_index"],
                target_ingredient_id=int(cand["candidate_ingredient_id"]),
                patient_age=ctx.get("age_at_admission"),
                gender=ctx.get("gender"),
                is_age_89_plus=bool(ctx.get("is_age_89_plus", False)),
                cfg=gnn_cfg,
            )
            graph_explanations.append(
                {
                    "model_evidence": {
                        "candidate_ingredient_id": cand["candidate_ingredient_id"],
                        "candidate_ingredient_name": cand["candidate_ingredient_name"],
                        "bpr_score": cand["model_score"],
                        "top_graph_relationships": exp["top_graph_relationships"],
                        "patient_feature_importances": exp["patient_feature_importances"],
                        "top_edge_deletion_abs_delta": exp["top_edge_deletion_abs_delta"],
                    },
                    "safety_rules": {
                        "ddi_status": cand["ddi_status"],
                        "contraindication_status": cand["contraindication_status"],
                        "severity": cand["severity"],
                        "rule_identifiers": cand["rule_identifiers"],
                        "final_eligibility_decision": cand["final_eligibility_decision"],
                        "is_eligible": cand["is_eligible"],
                        "explanation": cand["explanation"],
                    },
                    "missing_information": cand["missing_clinical_information"],
                }
            )

        unified_narrative = build_unified_xai_narrative(
            risk_assessment={
                ep: {
                    "p_gbm": lookup[hid]["predictions"]["lightgbm_p_gbm"],
                    "p_text": None,
                    "late_fusion_raw_prob": lookup[hid]["predictions"]["late_fusion_raw_prob"],
                    "calibrated_probability": lookup[hid]["predictions"]["calibrated_risk_probability"],
                    "calibration_status": lookup[hid]["predictions"]["calibration_status"],
                    "late_fusion_explanation": lookup[hid].get("late_fusion_explanation"),
                }
                for ep, lookup in (("mortality", mort_by_hadm), ("readmission_30d", readm_by_hadm))
                if hid in lookup
            },
            risk_xai={
                ep: {
                    "structured_shap": {
                        "top_contributing_features": lookup[hid]["model_evidence"]["structured_shap"],
                        "shap_base_value": lookup[hid]["model_evidence"]["shap_base_value"],
                        "predicted_p_gbm": lookup[hid]["predictions"]["lightgbm_p_gbm"],
                        "narrative": lookup[hid]["model_evidence"].get("shap_narrative"),
                    },
                    "clinical_note_integrated_gradients": {
                        "top_attributed_tokens": lookup[hid]["model_evidence"]["clinical_note_integrated_gradients"],
                        "status": lookup[hid]["model_evidence"]["note_attribution_status"],
                        "narrative": lookup[hid]["model_evidence"].get("ig_narrative"),
                    },
                }
                for ep, lookup in (("mortality", mort_by_hadm), ("readmission_30d", readm_by_hadm))
                if hid in lookup
            },
            medication_candidates=med_rec,
            medication_xai=graph_explanations[0] if graph_explanations else None,
            missing_information_warnings=[],
            is_synthetic=bool(ds_mort.is_synthetic),
        )
        unified_report = {
            "report_version": PHASE_8_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "patient_context": {
                "subject_id": sid,
                "hadm_id": hid,
                "split_group": "test",
                "is_synthetic": bool(ds_mort.is_synthetic),
                "data_source": ds_mort.data_source,
                "phi_notice": "Synthetic patient record; clinical notes masked to token attributions only.",
            },
            "narrative_summary": unified_narrative,
            "risk_prediction_explanations": {
                "section_purpose": "Branch A Risk Assessment Explanations (separate from medication ranking)",
                "mortality": mort_by_hadm.get(hid),
                "readmission_30d": readm_by_hadm.get(hid),
            },
            "medication_ranking_explanations": {
                "section_purpose": "Branch B Medication Decision Support Explanations (Clinician Review Only)",
                "output_label": CANDIDATE_OUTPUT_LABEL,
                "safety_rule_source": screener.rule_source,
                "is_synthetic_rules": screener.is_synthetic_rules,
                "eligible_candidates_count": len(med_rec["eligible_candidates"]),
                "flagged_candidates_count": len(med_rec["flagged_candidates"]),
                "unresolved_candidates_count": len(med_rec["unresolved_candidates"]),
                "candidate_explanations": graph_explanations,
                "safety_override_permitted": False,
            },
            "synthetic_disclaimer": (
                "SYNTHETIC DEVELOPMENT REPORT ONLY — not derived from real MIMIC-IV patient data "
                "or licensed DrugBank/RxNorm rules; not for clinical decision making."
            ),
        }

        out_file = output_dir / f"patient_{sid}_hadm_{hid}_xai_report.json"
        out_file.write_text(json.dumps(unified_report, indent=2) + "\n", encoding="utf-8")
        generated_files.append(str(out_file))
        report_summaries.append(
            {
                "subject_id": sid,
                "hadm_id": hid,
                "report_path": str(out_file),
                "has_mortality_risk": hid in mort_by_hadm,
                "has_readmission_risk": hid in readm_by_hadm,
                "eligible_candidates": len(med_rec["eligible_candidates"]),
            }
        )

    index_path = output_dir / "patient_reports_index.json"
    index_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_8_version": PHASE_8_VERSION,
        "is_synthetic": bool(ds_mort.is_synthetic),
        "report_count": len(report_summaries),
        "reports": report_summaries,
    }
    index_path.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "report_count": len(report_summaries),
        "report_files": generated_files,
        "index_json": str(index_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate unified Phase 8 patient XAI reports.")
    parser.add_argument("--max-patients", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=PATIENT_REPORTS_DIR)
    args = parser.parse_args(argv)

    res = generate_unified_patient_reports(
        output_dir=args.output_dir,
        max_patients=args.max_patients,
    )
    print(f"[UnifiedXAI] generated={res['report_count']} | index={res['index_json']}")
    return 0


if __name__ == "__main__":
    from ml.explainability.unified_report import main as _pkg_main

    raise SystemExit(_pkg_main())
