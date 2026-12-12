"""Evaluation suite for Branch B GraphSAGE+BPR ranking & deterministic safety screening."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ml.branch_b_medication.config import (
    BRANCH_B_ARTIFACTS_DIR,
    BRANCH_B_EVALUATIONS_DIR,
    BRANCH_B_VERSION,
    CONTRAINDICATIONS_SAMPLE_PATH,
    DDI_NOT_FOUND_DISCLAIMER,
    DRUGBANK_SAMPLE_PATH,
    GraphConfig,
)
from ml.branch_b_medication.graph_builder import HeteroGraphDataset, build_branch_b_graphs
from ml.branch_b_medication.graphsage_bpr import (
    load_graphsage_bpr_checkpoint,
    predict_for_unseen_patient,
)
from ml.branch_b_medication.pipeline import MedicationRecommendationPipeline
from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener


METRIC_DEFINITIONS: dict[str, str] = {
    "Precision@5": "Mean over test admissions with >=1 held-out mapped target ingredient of |Top5 ∩ Target| / min(5, num_candidates).",
    "Recall@5": "Mean over test admissions of |Top5 ∩ Target| / |Target|.",
    "NDCG@5": "Mean over test admissions of DCG@5 / IDCG@5 with binary relevance over held-out targets and log2(rank+1) discount.",
    "MRR": "Mean reciprocal rank (1 / first_target_rank) across the full ranked canonical ingredient catalog.",
    "Jaccard@5": "Mean over test admissions of |Top5 ∩ Target| / |Top5 ∪ Target|.",
    "F1@5": "Mean over test admissions of 2 * P@5 * R@5 / (P@5 + R@5) (0.0 when both are 0).",
    "ddi_rate_vs_active": "Fraction of returned candidates (denominator = total returned candidates across evaluated admissions) that trigger >=1 DDI rule against active historical ingredients.",
    "ddi_rate_intra_topk_pairs": "Fraction of unordered pairs among returned top-k candidates (denominator = sum of C(len(returned), 2) across admissions with >=2 returned candidates) triggering a DDI rule.",
}


def compute_ranking_metrics_for_lists(
    ranked_ingredient_ids_per_patient: list[list[int]],
    target_ingredient_ids_per_patient: list[set[int]],
    active_ingredient_ids_per_patient: list[list[int]],
    screener: SafetyScreener,
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Compute Precision@5, Recall@5, NDCG@5, MRR, Jaccard, F1, and DDI rates."""
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    mrrs: list[float] = []
    jaccards: list[float] = []
    f1s: list[float] = []

    returned_cand_total = 0
    returned_cand_with_active_ddi = 0
    intra_pair_total = 0
    intra_pair_ddi = 0

    for ranked_ids, targets, active_ids in zip(
        ranked_ingredient_ids_per_patient,
        target_ingredient_ids_per_patient,
        active_ingredient_ids_per_patient,
    ):
        if not targets:
            continue
        topk = ranked_ids[:k]
        denom_k = max(1, min(k, len(ranked_ids))) if topk else k
        hits = [1 if cid in targets else 0 for cid in topk]
        n_hits = sum(hits)

        p_val = float(n_hits) / float(denom_k) if topk else 0.0
        r_val = float(n_hits) / float(len(targets))
        precisions.append(p_val)
        recalls.append(r_val)
        f1s.append((2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0)

        union_sz = len(set(topk) | targets)
        jaccards.append(float(len(set(topk) & targets)) / float(union_sz) if union_sz else 0.0)

        dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(hits, start=1))
        ideal_len = min(len(targets), len(topk))
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        rr = 0.0
        for rank, cid in enumerate(ranked_ids, start=1):
            if cid in targets:
                rr = 1.0 / float(rank)
                break
        mrrs.append(rr)

        # Active-history DDI denominator: every returned candidate in top-k
        for cid in topk:
            returned_cand_total += 1
            if screener.screen_ddi(cid, active_ids)["ddi_status"] == "flagged":
                returned_cand_with_active_ddi += 1

        # Intra-list pairwise DDI denominator: unordered pairs within returned top-k
        for idx_a in range(len(topk)):
            for idx_b in range(idx_a + 1, len(topk)):
                intra_pair_total += 1
                pair_ddi = screener.screen_ddi(topk[idx_a], [topk[idx_b]])
                if pair_ddi["ddi_status"] == "flagged":
                    intra_pair_ddi += 1

    n_eval = len(precisions)
    return {
        "evaluated_admissions": n_eval,
        "precision_at_5": float(np.mean(precisions)) if n_eval else None,
        "recall_at_5": float(np.mean(recalls)) if n_eval else None,
        "ndcg_at_5": float(np.mean(ndcgs)) if n_eval else None,
        "mrr": float(np.mean(mrrs)) if n_eval else None,
        "jaccard_at_5": float(np.mean(jaccards)) if n_eval else None,
        "f1_at_5": float(np.mean(f1s)) if n_eval else None,
        "ddi_rate_vs_active": (
            float(returned_cand_with_active_ddi) / float(returned_cand_total)
            if returned_cand_total > 0
            else 0.0
        ),
        "ddi_vs_active_counts": {
            "flagged_candidates": returned_cand_with_active_ddi,
            "total_returned_candidates": returned_cand_total,
        },
        "ddi_rate_intra_topk_pairs": (
            float(intra_pair_ddi) / float(intra_pair_total) if intra_pair_total > 0 else 0.0
        ),
        "ddi_intra_topk_counts": {
            "flagged_pairs": intra_pair_ddi,
            "total_pairs": intra_pair_total,
        },
    }


def evaluate_seeded_safety_cases(screener: SafetyScreener) -> dict[str, Any]:
    """Verify deterministic safety rule detection on seeded illustrative synthetic cases."""
    cases = [
        {
            "case_id": "ddi_major_warfarin_aspirin",
            "candidate_ingredient_id": 2,
            "state": PatientClinicalState(
                active_ingredient_ids=[1],
                known_allergy_classes=[],
                diagnoses_icd=["42731"],
                labs={"inr": 2.0, "creatinine": 1.0},
                candidate_dose_mg=81.0,
                candidate_route="PO",
            ),
            "expected_ddi": "flagged",
            "expected_contra": "not_found",
            "expected_eligible": False,
        },
        {
            "case_id": "ddi_contraindicated_metformin_contrast",
            "candidate_ingredient_id": 7,
            "state": PatientClinicalState(
                active_ingredient_ids=[6],
                known_allergy_classes=[],
                diagnoses_icd=["25000"],
                labs={"creatinine": 1.0},
            ),
            "expected_ddi": "flagged",
            "expected_contra": "not_found",
            "expected_eligible": False,
        },
        {
            "case_id": "contra_organ_function_warfarin_high_inr",
            "candidate_ingredient_id": 1,
            "state": PatientClinicalState(
                active_ingredient_ids=[],
                known_allergy_classes=[],
                diagnoses_icd=["42731"],
                labs={"inr": 4.8},
            ),
            "expected_ddi": "not_found",
            "expected_contra": "flagged",
            "expected_eligible": False,
        },
        {
            "case_id": "contra_organ_function_metformin_high_creatinine",
            "candidate_ingredient_id": 6,
            "state": PatientClinicalState(
                active_ingredient_ids=[],
                known_allergy_classes=[],
                diagnoses_icd=["25000"],
                labs={"creatinine": 2.1},
            ),
            "expected_ddi": "not_found",
            "expected_contra": "flagged",
            "expected_eligible": False,
        },
        {
            "case_id": "contra_allergy_lisinopril_ace_inhibitor",
            "candidate_ingredient_id": 4,
            "state": PatientClinicalState(
                active_ingredient_ids=[],
                known_allergy_classes=["ace_inhibitor"],
                diagnoses_icd=["4019"],
            ),
            "expected_ddi": "not_found",
            "expected_contra": "flagged",
            "expected_eligible": False,
        },
        {
            "case_id": "contra_indication_ibuprofen_ckd_585",
            "candidate_ingredient_id": 8,
            "state": PatientClinicalState(
                active_ingredient_ids=[],
                known_allergy_classes=[],
                diagnoses_icd=["5859"],
            ),
            "expected_ddi": "not_found",
            "expected_contra": "flagged",
            "expected_eligible": False,
        },
        {
            "case_id": "unresolved_missing_allergy_history_for_lisinopril",
            "candidate_ingredient_id": 4,
            "state": PatientClinicalState(
                active_ingredient_ids=[],
                known_allergy_classes=None,
                diagnoses_icd=["4019"],
            ),
            "expected_ddi": "not_found",
            "expected_contra": "unresolved",
            "expected_eligible": False,
        },
        {
            "case_id": "eligible_not_found_with_mandatory_disclaimer",
            "candidate_ingredient_id": 7,
            "state": PatientClinicalState(
                active_ingredient_ids=[1],
                known_allergy_classes=[],
                diagnoses_icd=["4019"],
            ),
            "expected_ddi": "not_found",
            "expected_contra": "not_found",
            "expected_eligible": True,
        },
    ]

    case_results: list[dict[str, Any]] = []
    passed = 0
    for c in cases:
        res = screener.screen_candidate(
            candidate_ingredient_id=c["candidate_ingredient_id"],
            candidate_rank=1,
            model_score=0.99,
            patient_state=c["state"],
        )
        ok = (
            res["ddi_status"] == c["expected_ddi"]
            and res["contraindication_status"] == c["expected_contra"]
            and res["is_eligible"] == c["expected_eligible"]
            and (res["ddi_status"] != "not_found" or res["ddi_disclaimer"] == DDI_NOT_FOUND_DISCLAIMER)
        )
        if ok:
            passed += 1
        case_results.append(
            {
                "case_id": c["case_id"],
                "passed": ok,
                "observed_ddi_status": res["ddi_status"],
                "observed_contraindication_status": res["contraindication_status"],
                "observed_is_eligible": res["is_eligible"],
                "decision": res["final_eligibility_decision"],
                "rule_identifiers": res["rule_identifiers"],
            }
        )

    return {
        "total_seeded_cases": len(cases),
        "passed_cases": passed,
        "detection_accuracy": float(passed) / float(len(cases)),
        "is_synthetic_rules": screener.is_synthetic_rules,
        "cases": case_results,
    }


def evaluate_branch_b(
    *,
    dataset: HeteroGraphDataset | None = None,
    checkpoint_path: Path = BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt",
    eval_dir: Path = BRANCH_B_EVALUATIONS_DIR,
    drugbank_path: Path = DRUGBANK_SAMPLE_PATH,
    contraindications_path: Path = CONTRAINDICATIONS_SAMPLE_PATH,
    screener: SafetyScreener | None = None,
    task_name: str = "readmission_30d",
    data_source: str = "synthetic",
) -> dict[str, Any]:
    """Evaluate raw GraphSAGE+BPR ranking, safety-screened eligible ranking, and seeded rules."""
    ds = dataset or build_branch_b_graphs(
        cfg=GraphConfig(task_name=task_name, data_source=data_source),
        drugbank_path=drugbank_path,
        contraindications_path=contraindications_path,
    )
    active_screener = (
        screener
        if screener is not None
        else SafetyScreener.from_synthetic_reference_csvs(
            drugbank_path=drugbank_path,
            contraindications_path=contraindications_path,
        )
    )
    pipeline = MedicationRecommendationPipeline(
        checkpoint_path=checkpoint_path,
        safety_screener=active_screener,
    )
    model, payload = load_graphsage_bpr_checkpoint(checkpoint_path)

    test_bundle = ds.splits["test"]
    raw_ranked_all: list[list[int]] = []
    screened_eligible_ranked: list[list[int]] = []
    targets_all: list[set[int]] = []
    active_all: list[list[int]] = []

    eligible_total = 0
    flagged_total = 0
    unresolved_total = 0

    for ctx in test_bundle.patient_contexts:
        t_ings = set(int(x) for x in ctx["target_ingredient_ids"])
        if not t_ings:
            continue
        hist_ings = [int(x) for x in ctx["historical_ingredient_ids"]]
        diags = list(ctx["diagnoses_icd"])

        # Raw inductive GraphSAGE+BPR scores (no retraining!)
        raw_list = predict_for_unseen_patient(
            model,
            diagnoses_icd=diags,
            historical_ingredient_ids=hist_ings,
            diagnosis_vocab=payload["diagnosis_vocab"],
            medication_vocab=payload["medication_vocab"],
            medication_catalog=payload["medication_catalog"],
            diag_med_edge_index=payload["diag_med_edge_index"],
            patient_age=ctx.get("age_at_admission"),
            gender=ctx.get("gender"),
            is_age_89_plus=bool(ctx.get("is_age_89_plus", False)),
        )
        raw_ids = [int(r["ingredient_id"]) for r in raw_list]

        # Deterministic safety-screened recommendation using available pre-index clinical context
        state = PatientClinicalState(
            active_ingredient_ids=hist_ings,
            known_allergy_classes=[],  # No allergy field in current synthetic generator; assessed baseline empty
            diagnoses_icd=diags,
            labs={
                "creatinine": ctx.get("creatinine"),
                "inr": ctx.get("inr"),
            },
            candidate_dose_mg=None,
            candidate_route=ctx["observed_routes"][0] if ctx.get("observed_routes") else None,
        )
        rec = pipeline.recommend_candidates(
            diagnoses_icd=diags,
            historical_ingredient_ids=hist_ings,
            patient_state=state,
            patient_age=ctx.get("age_at_admission"),
            gender=ctx.get("gender"),
            is_age_89_plus=bool(ctx.get("is_age_89_plus", False)),
            top_k=5,
        )

        eligible_total += len(rec["eligible_candidates"])
        flagged_total += len(rec["flagged_candidates"])
        unresolved_total += len(rec["unresolved_candidates"])

        elig_ids = [int(c["candidate_ingredient_id"]) for c in rec["eligible_candidates"]]
        raw_ranked_all.append(raw_ids)
        screened_eligible_ranked.append(elig_ids)
        targets_all.append(t_ings)
        active_all.append(hist_ings)

    raw_metrics = compute_ranking_metrics_for_lists(
        raw_ranked_all, targets_all, active_all, active_screener, k=5
    )
    screened_metrics = compute_ranking_metrics_for_lists(
        screened_eligible_ranked, targets_all, active_all, active_screener, k=5
    )
    seeded_safety = evaluate_seeded_safety_cases(active_screener)

    ranking_report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch_b_version": BRANCH_B_VERSION,
        "task_name": ds.task_name,
        "data_source": ds.data_source,
        "is_synthetic": ds.is_synthetic,
        "split_evaluated": "test",
        "metric_definitions": METRIC_DEFINITIONS,
        "raw_graphsage_bpr": raw_metrics,
        "safety_screened_eligible": screened_metrics,
        "disclaimer": (
            "Unobserved medications in BPR evaluation are negative samples, never clinically proven unsuitable. "
            "Synthetic metrics validate software behavior only."
        ),
    }

    safety_report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch_b_version": BRANCH_B_VERSION,
        "data_source": ds.data_source,
        "is_synthetic": ds.is_synthetic,
        "rule_source": active_screener.rule_source,
        "is_synthetic_rules": active_screener.is_synthetic_rules,
        "test_cohort_screening_counts": {
            "evaluated_admissions": len(targets_all),
            "eligible_candidates": eligible_total,
            "flagged_candidates": flagged_total,
            "unresolved_candidates": unresolved_total,
            "note": (
                "Unresolved counts reflect candidates with dosage/organ_function/route rules where a specific "
                "pre-order lab or dose was not available in the admission snapshot."
            ),
        },
        "seeded_safety_cases": seeded_safety,
    }

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "branch_b_version": BRANCH_B_VERSION,
        "task_name": ds.task_name,
        "data_source": ds.data_source,
        "is_synthetic": ds.is_synthetic,
        "is_synthetic_rules": active_screener.is_synthetic_rules,
        "raw_ranking_test": raw_metrics,
        "safety_screened_test": screened_metrics,
        "candidate_bucket_counts": {
            "eligible": eligible_total,
            "flagged": flagged_total,
            "unresolved": unresolved_total,
        },
        "seeded_safety_accuracy": seeded_safety["detection_accuracy"],
    }

    run_report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "branch_b_version": BRANCH_B_VERSION,
        "task_name": ds.task_name,
        "data_source": ds.data_source,
        "is_synthetic": ds.is_synthetic,
        "is_synthetic_rules": active_screener.is_synthetic_rules,
        "leakage_audit": ds.leakage_audit,
        "ranking_summary": {
            "raw": raw_metrics,
            "safety_screened": screened_metrics,
        },
        "safety_summary": safety_report["test_cohort_screening_counts"],
        "seeded_safety_summary": {
            "passed": seeded_safety["passed_cases"],
            "total": seeded_safety["total_seeded_cases"],
        },
        "artifacts": {
            "checkpoint_pt": str(checkpoint_path),
            "medication_ranking_metrics_json": str(eval_dir / "medication_ranking_metrics.json"),
            "safety_screening_results_json": str(eval_dir / "safety_screening_results.json"),
            "evaluation_summary_json": str(eval_dir / "evaluation_summary.json"),
            "branch_b_run_report_json": str(eval_dir / "branch_b_run_report.json"),
        },
    }

    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "medication_ranking_metrics.json").write_text(
        json.dumps(ranking_report, indent=2) + "\n", encoding="utf-8"
    )
    (eval_dir / "safety_screening_results.json").write_text(
        json.dumps(safety_report, indent=2) + "\n", encoding="utf-8"
    )
    (eval_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (eval_dir / "branch_b_run_report.json").write_text(
        json.dumps(run_report, indent=2) + "\n", encoding="utf-8"
    )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Branch B medication ranking & safety screening.")
    parser.add_argument("--task", default="readmission_30d", choices=["readmission_30d", "mortality"])
    parser.add_argument("--source", default="synthetic", choices=["synthetic", "mimic_iv"])
    parser.add_argument("--checkpoint", type=Path, default=BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt")
    parser.add_argument("--eval-dir", type=Path, default=BRANCH_B_EVALUATIONS_DIR)
    args = parser.parse_args(argv)

    summary = evaluate_branch_b(
        checkpoint_path=args.checkpoint,
        eval_dir=args.eval_dir,
        task_name=args.task,
        data_source=args.source,
    )
    raw = summary["raw_ranking_test"]
    scr = summary["safety_screened_test"]
    print(
        f"[EvaluateMeds:{args.task}] test_adm={raw['evaluated_admissions']} | "
        f"raw_P@5={raw['precision_at_5']:.3f} R@5={raw['recall_at_5']:.3f} NDCG@5={raw['ndcg_at_5']:.3f} | "
        f"screened_DDI_vs_active={scr['ddi_rate_vs_active']:.3f} | "
        f"seeded_safety={summary['seeded_safety_accuracy']:.2%}"
    )
    return 0


if __name__ == "__main__":
    from ml.evaluation.evaluate_meds import main as _pkg_main

    raise SystemExit(_pkg_main())
