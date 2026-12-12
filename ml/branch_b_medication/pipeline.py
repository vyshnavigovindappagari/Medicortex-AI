"""End-to-end Branch B Medication Candidate Ranking & Safety Screening Pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .config import (
    BRANCH_B_ARTIFACTS_DIR,
    CANDIDATE_OUTPUT_LABEL,
    CONTRAINDICATIONS_SAMPLE_PATH,
    DRUGBANK_SAMPLE_PATH,
)
from .graphsage_bpr import load_graphsage_bpr_checkpoint, predict_for_unseen_patient
from .safety_screener import PatientClinicalState, SafetyScreener


class MedicationRecommendationPipeline:
    """Inductive GraphSAGE+BPR ranker coupled with independent deterministic safety screening."""

    def __init__(
        self,
        *,
        checkpoint_path: Path = BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt",
        safety_screener: SafetyScreener | None = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.model, self.bundle = load_graphsage_bpr_checkpoint(checkpoint_path)
        self.safety_screener = (
            safety_screener
            if safety_screener is not None
            else SafetyScreener.from_synthetic_reference_csvs(
                drugbank_path=DRUGBANK_SAMPLE_PATH,
                contraindications_path=CONTRAINDICATIONS_SAMPLE_PATH,
            )
        )

    def recommend_candidates(
        self,
        *,
        diagnoses_icd: list[str],
        historical_ingredient_ids: list[int],
        patient_state: PatientClinicalState | None = None,
        patient_age: float | None = 60.0,
        gender: str | None = None,
        is_age_89_plus: bool = False,
        top_k: int | None = 5,
    ) -> dict[str, Any]:
        """Rank candidates inductively and run deterministic DDI & contraindication screening.

        Never returns flagged or unresolved candidates in `eligible_candidates`.
        """
        raw_ranked = predict_for_unseen_patient(
            self.model,
            diagnoses_icd=diagnoses_icd,
            historical_ingredient_ids=historical_ingredient_ids,
            diagnosis_vocab=self.bundle["diagnosis_vocab"],
            medication_vocab=self.bundle["medication_vocab"],
            medication_catalog=self.bundle["medication_catalog"],
            diag_med_edge_index=self.bundle["diag_med_edge_index"],
            patient_age=patient_age,
            gender=gender,
            is_age_89_plus=is_age_89_plus,
        )

        selected_ranked = raw_ranked[:top_k] if top_k is not None else raw_ranked
        effective_state = (
            patient_state
            if patient_state is not None
            else PatientClinicalState(
                active_ingredient_ids=list(historical_ingredient_ids),
                diagnoses_icd=list(diagnoses_icd),
            )
        )

        screened_all: list[dict[str, Any]] = []
        eligible_candidates: list[dict[str, Any]] = []
        flagged_candidates: list[dict[str, Any]] = []
        unresolved_candidates: list[dict[str, Any]] = []

        for cand in selected_ranked:
            screened = self.safety_screener.screen_candidate(
                candidate_ingredient_id=cand["ingredient_id"],
                candidate_ingredient_name=cand["ingredient_name"],
                candidate_rank=cand["rank"],
                model_score=cand["bpr_score"],
                patient_state=effective_state,
            )
            screened_all.append(screened)
            if screened["is_eligible"]:
                eligible_candidates.append(screened)
            elif screened["final_eligibility_decision"] in (
                "flagged_excluded_severe",
                "flagged_caution",
            ):
                flagged_candidates.append(screened)
            else:
                unresolved_candidates.append(screened)

        # Defense-in-depth invariant: unsafe or unresolved candidates must never be eligible
        assert all(
            c["ddi_status"] == "not_found" and c["contraindication_status"] == "not_found"
            for c in eligible_candidates
        )

        return {
            "output_label": CANDIDATE_OUTPUT_LABEL,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "task_name": self.bundle.get("task_name"),
            "data_source": self.bundle.get("data_source"),
            "is_synthetic": bool(self.bundle.get("is_synthetic", True)),
            "safety_rule_source": self.safety_screener.rule_source,
            "is_synthetic_rules": self.safety_screener.is_synthetic_rules,
            "inductive_retraining_required": False,
            "top_k_considered": len(selected_ranked),
            "eligible_candidates": eligible_candidates,
            "flagged_candidates": flagged_candidates,
            "unresolved_candidates": unresolved_candidates,
            "all_screened_candidates": screened_all,
            "clinical_notice": (
                "Decision-support candidates only; clinician review required. "
                "Do not auto-prescribe."
            ),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unseen-patient Branch B medication candidate ranking & safety screening."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=BRANCH_B_ARTIFACTS_DIR / "graphsage_bpr.pt",
    )
    parser.add_argument("--diagnoses", nargs="*", default=["4019", "42731"])
    parser.add_argument("--active-ingredients", nargs="*", type=int, default=[1])
    parser.add_argument("--allergy-classes", nargs="*", default=[])
    parser.add_argument("--creatinine", type=float, default=1.0)
    parser.add_argument("--inr", type=float, default=2.2)
    parser.add_argument("--dose-mg", type=float, default=500.0)
    parser.add_argument("--route", type=str, default="PO")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    pipeline = MedicationRecommendationPipeline(checkpoint_path=args.checkpoint)
    state = PatientClinicalState(
        active_ingredient_ids=list(args.active_ingredients),
        known_allergy_classes=list(args.allergy_classes),
        diagnoses_icd=list(args.diagnoses),
        labs={"creatinine": args.creatinine, "inr": args.inr},
        candidate_dose_mg=args.dose_mg,
        candidate_route=args.route,
    )
    result = pipeline.recommend_candidates(
        diagnoses_icd=list(args.diagnoses),
        historical_ingredient_ids=list(args.active_ingredients),
        patient_state=state,
        top_k=args.top_k,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    from ml.branch_b_medication.pipeline import main as _pkg_main

    raise SystemExit(_pkg_main())
