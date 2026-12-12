"""Clinical ML, deterministic Safety, XAI, and Unified CDSS service layer (Phase 9)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session
import torch

from ml.branch_a_risk.clinical_bert_model import uniform_mean_pool
from ml.branch_a_risk.late_fusion_mlp import build_fusion_features
from ml.branch_b_medication.config import (
    CANDIDATE_OUTPUT_LABEL,
    CONTRAINDICATIONS_SAMPLE_PATH,
    DRUGBANK_SAMPLE_PATH,
)
from ml.branch_b_medication.graphsage_bpr import predict_for_unseen_patient
from ml.branch_b_medication.safety_screener import PatientClinicalState, SafetyScreener
from ml.data_pipeline.text_preprocessor import clean_clinical_note
from ml.explainability.config import GnnExplainerConfig
from ml.explainability.gnn_explainer import explain_candidate_for_patient
from ml.explainability.integrated_gradients import compute_chunk_integrated_gradients
from ml.explainability.shap_explainer import _extract_positive_class_shap

from ..core.config import PROJECT_ROOT, settings
from ..models.safety import ContraindicationRule, DdiRule
from ..schemas.clinical_support import (
    EndpointRiskOutput,
    MedicationRecommendationResponse,
    PatientClinicalInput,
    PatientValidationResponse,
    RiskPredictionResponse,
    SafetyRuleSourceMode,
    SafetyScreenResponse,
    ScreenedCandidateResult,
    TaskEndpoint,
    UnifiedCdssResponse,
)
from .exceptions import DomainValidationError
from .model_registry import BranchAEndpointBundle, ModelRegistry
from .prediction_history_service import append_prediction_history

NON_CLINICAL_NOTICE = (
    "Decision-support research software trained on synthetic development data (is_synthetic=True). "
    "Not clinically validated and must never be used to automatically prescribe medication."
)

_MODEL_LIMITATIONS: list[str] = [
    "Trained on synthetic development data (is_synthetic=True); not clinically validated.",
    "PhysioNet MIMIC-IV credentialed access is pending; outputs must not guide real clinical care.",
    "Predictions reflect pre-index features only and are not confirmed medical diagnoses.",
]


def _enforce_endpoint_leakage_rules(
    patient: PatientClinicalInput,
    endpoint: str | None = None,
) -> None:
    """Reject billing diagnoses on retrospective predictions and discharge summaries on mortality."""
    for diag in patient.pre_index_diagnoses:
        if diag.is_billing_code:
            raise DomainValidationError(
                f"Temporal leakage rejected: final billing diagnosis '{diag.icd_code}' "
                "cannot enter pre-index prediction features."
            )
    if endpoint == "mortality" and patient.note_is_discharge_summary:
        raise DomainValidationError(
            "Temporal leakage rejected: discharge summaries cannot enter the 24-hour mortality endpoint."
        )


def _prepare_structured_vector(
    patient: PatientClinicalInput,
    bundle: BranchAEndpointBundle,
) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Transform PatientClinicalInput into 93-dim x_s using train-fitted imputer & scaler ONLY."""
    meta = bundle.structured_meta
    cont_cols: list[str] = list(meta["continuous_columns"])
    ind_cols: list[str] = list(meta["indicator_columns"])
    feature_cols: list[str] = list(meta["feature_columns"])

    # Aggregate raw vitals & labs by metric name (combining vitals_and_labs + timestamped_measurements)
    values_by_metric: dict[str, list[float]] = {}
    for k, v in patient.vitals_and_labs.items():
        if v is not None:
            values_by_metric.setdefault(str(k).strip().lower(), []).append(float(v))
    for meas in patient.timestamped_measurements:
        values_by_metric.setdefault(meas.name.strip().lower(), []).append(float(meas.value))

    raw_row: dict[str, float] = {}
    indicators: dict[str, int] = {}
    missing_warnings: list[str] = []

    raw_row["age_at_admission"] = (
        float(np.clip(patient.age_at_admission, 18.0, 89.0))
        if patient.age_at_admission is not None
        else np.nan
    )
    if patient.age_at_admission is None:
        missing_warnings.append("age_at_admission missing; imputed using training median.")
    raw_row["icu_stay_count"] = float(patient.icu_stay_count)

    # Identify vital/lab metric stems from feature columns (*_missing except clinical_note_missing)
    metric_stems = [
        col[: -len("_missing")]
        for col in ind_cols
        if col.endswith("_missing") and col != "clinical_note_missing"
    ]
    for stem in metric_stems:
        vals = values_by_metric.get(stem, [])
        if vals:
            raw_row[f"{stem}_last"] = vals[-1]
            raw_row[f"{stem}_mean"] = float(np.mean(vals))
            raw_row[f"{stem}_min"] = float(np.min(vals))
            raw_row[f"{stem}_max"] = float(np.max(vals))
            raw_row[f"{stem}_count"] = float(len(vals))
            raw_row[f"{stem}_out_of_range_count"] = 0.0
            indicators[f"{stem}_missing"] = 0
        else:
            raw_row[f"{stem}_last"] = np.nan
            raw_row[f"{stem}_mean"] = np.nan
            raw_row[f"{stem}_min"] = np.nan
            raw_row[f"{stem}_max"] = np.nan
            raw_row[f"{stem}_count"] = 0.0
            raw_row[f"{stem}_out_of_range_count"] = 0.0
            indicators[f"{stem}_missing"] = 1
            missing_warnings.append(f"Pre-index measurement '{stem}' missing.")

    has_note = bool(
        patient.clinical_note_text
        and clean_clinical_note(patient.clinical_note_text)
        and not (bundle.endpoint == "mortality" and patient.note_is_discharge_summary)
    )
    raw_row["clinical_note_count"] = 1.0 if has_note else 0.0
    indicators["clinical_note_missing"] = 0 if has_note else 1
    if not has_note:
        missing_warnings.append("Eligible pre-index clinical note unavailable (zero text embedding used).")

    diag_codes = [d.icd_code.strip().upper() for d in patient.pre_index_diagnoses if not d.is_billing_code]
    raw_row["dx_count_pre_index"] = float(len(set(diag_codes)))
    raw_row["rx_count_pre_index"] = float(len(patient.historical_medications))
    raw_row["rx_historical_count_pre_index"] = float(
        sum(1 for m in patient.historical_medications if m.is_historical)
    )

    indicators["gender_is_female"] = 1 if patient.gender == "F" else 0
    indicators["is_age_89_plus_flag"] = 1 if patient.is_age_89_plus else 0
    indicators["has_icu_stay"] = 1 if (patient.has_icu_stay or patient.icu_stay_count > 0) else 0

    for comorb_name, prefixes in bundle.comorbidity_prefixes.items():
        col = f"dx_has_{comorb_name}"
        matched = any(code.startswith(pfx.upper()) for code in diag_codes for pfx in prefixes)
        indicators[col] = 1 if matched else 0

    cont_arr = np.array([[raw_row.get(c, np.nan) for c in cont_cols]], dtype=np.float64)
    imputed_cont = bundle.imputer.transform(cont_arr)
    scaled_cont = bundle.scaler.transform(imputed_cont)

    full_map: dict[str, float] = {}
    for col, val in zip(cont_cols, scaled_cont[0].tolist()):
        full_map[col] = float(val)
    for col in ind_cols:
        full_map[col] = float(indicators.get(col, 0))

    x_s = np.array([[full_map[col] for col in feature_cols]], dtype=np.float32)
    if x_s.shape != (1, len(feature_cols)):
        raise DomainValidationError(
            f"Preprocessed feature vector shape mismatch: expected (1, {len(feature_cols)}), got {x_s.shape}."
        )
    if np.isnan(x_s).any() or np.isinf(x_s).any():
        raise DomainValidationError("Preprocessed feature vector contains invalid NaN/Inf values.")

    summary = {
        "feature_count": len(feature_cols),
        "diagnoses_count": len(diag_codes),
        "historical_medications_count": len(patient.historical_medications),
        "has_eligible_note": has_note,
    }
    return x_s, summary, missing_warnings


def _encode_bert_note(
    patient: PatientClinicalInput,
    bundle: BranchAEndpointBundle,
    *,
    include_clinical_note: bool,
) -> tuple[np.ndarray, float | None, bool, dict[str, Any] | None]:
    """Encode cleaned pre-index clinical note using saved Bio_ClinicalBERT without returning raw text."""
    text_dim = int(bundle.bert_meta.get("hidden_size", 768))
    if not include_clinical_note or not patient.clinical_note_text:
        return np.zeros((1, text_dim), dtype=np.float32), None, True, None

    cleaned = clean_clinical_note(patient.clinical_note_text)
    if not cleaned:
        return np.zeros((1, text_dim), dtype=np.float32), None, True, None

    tok = bundle.bert_tokenizer
    enc = tok(
        cleaned,
        truncation=True,
        max_length=int(bundle.bert_meta.get("max_length", 512)),
        padding=False,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = bundle.bert_classifier.encoder(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        )
        pooled = uniform_mean_pool(outputs.last_hidden_state, enc["attention_mask"])
        logit = bundle.bert_classifier.classifier(pooled).squeeze(-1)
        p_text = float(torch.sigmoid(logit).item())

    chunk_payload = {
        "note_id": "runtime_note",
        "chunk_index": 0,
        "input_ids": enc["input_ids"][0].tolist(),
        "attention_mask": enc["attention_mask"][0].tolist(),
    }
    return pooled.cpu().numpy().astype(np.float32), p_text, False, chunk_payload


def validate_patient_clinical_input(
    patient: PatientClinicalInput,
    registry: ModelRegistry,
) -> PatientValidationResponse:
    """Validate clinical snapshot, enforce leakage controls, and report missing information."""
    _enforce_endpoint_leakage_rules(patient, endpoint=None)
    bundle = registry.get_branch_a("readmission_30d")
    _, summary, missing_warnings = _prepare_structured_vector(patient, bundle)
    return PatientValidationResponse(
        valid=True,
        normalized_feature_summary=summary,
        missing_clinical_fields=missing_warnings,
        leakage_checks_passed=True,
        is_synthetic_model_context=True,
        clinical_notice=NON_CLINICAL_NOTICE,
    )


def predict_risk_endpoints(
    patient: PatientClinicalInput,
    *,
    task: Literal["mortality", "readmission_30d", "both"],
    include_clinical_note: bool,
    registry: ModelRegistry,
    user_id: int | None = None,
    user_role: str | None = None,
    record_history: bool = True,
) -> RiskPredictionResponse:
    """Run Branch A LightGBM, Bio_ClinicalBERT, Late-Fusion MLP, and Calibration."""
    endpoints: tuple[TaskEndpoint, ...] = (
        ("mortality", "readmission_30d") if task == "both" else (task,)
    )
    results: dict[str, EndpointRiskOutput] = {}

    for ep in endpoints:
        _enforce_endpoint_leakage_rules(patient, endpoint=ep)
        bundle = registry.get_branch_a(ep)
        x_s, _, missing_warnings = _prepare_structured_vector(patient, bundle)

        p_gbm = float(bundle.lgb_model.predict_proba(x_s)[:, 1][0])
        z_t, p_text, missing_note_used, _ = _encode_bert_note(
            patient, bundle, include_clinical_note=include_clinical_note
        )
        z_f = build_fusion_features(x_s, np.array([p_gbm], dtype=np.float64), z_t)

        with torch.no_grad():
            raw_logit = bundle.mlp_model(torch.tensor(z_f, dtype=torch.float32)).squeeze(-1)
            raw_prob = float(torch.sigmoid(raw_logit).item())

        p_hat = float(bundle.calibrator.predict_calibrated(np.array([raw_prob]))[0])
        cal_status = str(bundle.cal_meta.get("status", "experimental_small_sample"))
        preproc_ver = str(bundle.structured_meta.get("config_version", "5C.1.0"))
        model_ver = str(bundle.lgb_meta.get("branch_a_version", "6.1.0"))
        schema_hash = str(bundle.lgb_meta.get("feature_schema_hash", ""))
        margin = abs(p_hat - 0.5)
        conf_level = (
            "experimental_low_margin"
            if margin < 0.15
            else f"{cal_status}_margin_{round(margin, 2)}"
        )
        uncertainty_note = (
            f"Calibrator status={cal_status}; distance from 0.5 threshold={margin:.3f}. "
            + (
                f"Missing clinical inputs detected ({len(missing_warnings)} warning(s)); "
                "relying on training median imputation/zero-text fallback."
                if missing_warnings
                else "All configured pre-index feature inputs evaluated."
            )
        )

        ep_out = EndpointRiskOutput(
            endpoint=ep,
            p_gbm=p_gbm,
            p_text=p_text,
            late_fusion_raw_prob=raw_prob,
            calibrated_probability=p_hat,
            calibration_method=str(bundle.cal_meta.get("method", "platt")),
            calibration_status=cal_status,
            missing_note_fallback_used=missing_note_used,
            missing_information_warnings=missing_warnings,
            is_synthetic=True,
            data_source=str(bundle.lgb_meta.get("data_source", "synthetic")),
            model_version=model_ver,
            preprocessing_version=preproc_ver,
            feature_schema_hash=schema_hash,
            confidence_level=conf_level,
            uncertainty_note=uncertainty_note,
            model_limitations=list(_MODEL_LIMITATIONS),
        )
        results[ep] = ep_out
        if record_history:
            append_prediction_history(
                request_type="risk_prediction",
                endpoint=ep,
                p_gbm=p_gbm,
                p_text=p_text,
                late_fusion_raw_prob=raw_prob,
                calibrated_probability=p_hat,
                model_version=model_ver,
                preprocessing_version=preproc_ver,
                feature_schema_hash=schema_hash,
                is_synthetic=True,
                missing_warnings_count=len(missing_warnings),
                clinical_notice=NON_CLINICAL_NOTICE,
                user_id=user_id,
                user_role=user_role,
            )

    return RiskPredictionResponse(
        generated_at_utc=datetime.now(timezone.utc),
        predictions=results,
        is_synthetic=True,
        clinical_notice=NON_CLINICAL_NOTICE,
    )


def _resolve_safety_screener(
    db: Session,
    mode: SafetyRuleSourceMode,
) -> tuple[SafetyScreener, int]:
    """Resolve PostgreSQL safety ORM screener vs explicit synthetic reference fallback."""
    ddi_count = int(db.execute(select(func.count()).select_from(DdiRule)).scalar_one())
    contra_count = int(
        db.execute(select(func.count()).select_from(ContraindicationRule)).scalar_one()
    )
    db_rule_count = ddi_count + contra_count

    if mode == "synthetic_reference":
        raw_ddi = Path(settings.DRUGBANK_REFERENCE_PATH)
        ddi_csv = raw_ddi if raw_ddi.is_absolute() else (PROJECT_ROOT / raw_ddi).resolve()
        if not ddi_csv.is_file():
            ddi_csv = DRUGBANK_SAMPLE_PATH
        return (
            SafetyScreener.from_synthetic_reference_csvs(
                drugbank_path=ddi_csv,
                contraindications_path=CONTRAINDICATIONS_SAMPLE_PATH,
            ),
            db_rule_count,
        )

    if mode == "postgresql" or db_rule_count > 0:
        return SafetyScreener.from_db_session(db), db_rule_count

    # Auto mode fallback when dev PostgreSQL safety schema has 0 rules
    raw_ddi = Path(settings.DRUGBANK_REFERENCE_PATH)
    ddi_csv = raw_ddi if raw_ddi.is_absolute() else (PROJECT_ROOT / raw_ddi).resolve()
    if not ddi_csv.is_file():
        ddi_csv = DRUGBANK_SAMPLE_PATH
    return (
        SafetyScreener.from_synthetic_reference_csvs(
            drugbank_path=ddi_csv,
            contraindications_path=CONTRAINDICATIONS_SAMPLE_PATH,
        ),
        db_rule_count,
    )


def _build_safety_state(patient: PatientClinicalInput) -> tuple[PatientClinicalState, list[str]]:
    """Construct deterministic PatientClinicalState and detect missing safety context."""
    missing_warnings: list[str] = []

    hist_ings = sorted(
        {
            int(m.ingredient_id)
            for m in patient.historical_medications
            if m.ingredient_id is not None
        }
    )
    active_ings = (
        list(patient.active_ingredient_ids)
        if patient.active_ingredient_ids is not None
        else (hist_ings if patient.historical_medications else None)
    )
    if active_ings is None:
        missing_warnings.append("Active medication ingredient list unavailable; DDI checks may return unresolved.")
    if patient.known_allergy_classes is None:
        missing_warnings.append("Allergy history not provided; allergy rules will return unresolved if applicable.")

    labs: dict[str, float | None] = {}
    for metric, val in patient.vitals_and_labs.items():
        if val is not None:
            labs[metric.strip().lower()] = float(val)
    for meas in patient.timestamped_measurements:
        labs[meas.name.strip().lower()] = float(meas.value)

    diags = [d.icd_code.strip() for d in patient.pre_index_diagnoses if not d.is_billing_code]
    return (
        PatientClinicalState(
            active_ingredient_ids=active_ings,
            known_allergy_classes=patient.known_allergy_classes,
            diagnoses_icd=diags,
            labs=labs,
            candidate_dose_mg=patient.candidate_dose_mg,
            candidate_route=patient.candidate_route,
        ),
        missing_warnings,
    )


def recommend_medications_with_safety(
    patient: PatientClinicalInput,
    *,
    top_k: int,
    rule_source_mode: SafetyRuleSourceMode,
    db: Session,
    registry: ModelRegistry,
) -> MedicationRecommendationResponse:
    """Rank medications inductively via GraphSAGE+BPR and screen strictly via SafetyScreener."""
    _enforce_endpoint_leakage_rules(patient, endpoint=None)
    b_bundle = registry.get_branch_b()
    payload = b_bundle.payload

    hist_ings = sorted(
        {int(m.ingredient_id) for m in patient.historical_medications if m.ingredient_id is not None}
    )
    if patient.active_ingredient_ids:
        hist_context = sorted(set(hist_ings) | set(patient.active_ingredient_ids))
    else:
        hist_context = hist_ings
    diags = [d.icd_code.strip() for d in patient.pre_index_diagnoses if not d.is_billing_code]

    raw_ranked = predict_for_unseen_patient(
        b_bundle.model,
        diagnoses_icd=diags,
        historical_ingredient_ids=hist_context,
        diagnosis_vocab=payload["diagnosis_vocab"],
        medication_vocab=payload["medication_vocab"],
        medication_catalog=payload["medication_catalog"],
        diag_med_edge_index=payload["diag_med_edge_index"],
        patient_age=patient.age_at_admission,
        gender=patient.gender,
        is_age_89_plus=patient.is_age_89_plus,
    )

    screener, db_rule_count = _resolve_safety_screener(db, rule_source_mode)
    safety_state, state_warnings = _build_safety_state(patient)
    if db_rule_count == 0 and screener.is_synthetic_rules:
        state_warnings.append(
            "PostgreSQL safety tables contain 0 rules; screening ran against synthetic reference fixtures."
        )

    eligible: list[ScreenedCandidateResult] = []
    flagged: list[ScreenedCandidateResult] = []
    unresolved: list[ScreenedCandidateResult] = []

    selected = raw_ranked[:top_k]
    for cand in selected:
        verdict = screener.screen_candidate(
            candidate_ingredient_id=int(cand["ingredient_id"]),
            candidate_ingredient_name=str(cand["ingredient_name"]),
            candidate_rank=int(cand["rank"]),
            model_score=float(cand["bpr_score"]),
            patient_state=safety_state,
        )
        item = ScreenedCandidateResult(**verdict)
        if item.is_eligible:
            eligible.append(item)
        elif item.final_eligibility_decision in ("flagged_excluded_severe", "flagged_caution"):
            flagged.append(item)
        else:
            unresolved.append(item)

    return MedicationRecommendationResponse(
        output_label=CANDIDATE_OUTPUT_LABEL,
        generated_at_utc=datetime.now(timezone.utc),
        inductive_retraining_required=False,
        top_k_considered=len(selected),
        eligible_candidates=eligible,
        flagged_candidates=flagged,
        unresolved_candidates=unresolved,
        safety_rule_source=screener.rule_source,
        is_synthetic=True,
        is_synthetic_rules=screener.is_synthetic_rules,
        missing_information_warnings=state_warnings,
        clinical_notice=NON_CLINICAL_NOTICE,
    )


def screen_candidates_only(
    candidate_ingredient_ids: list[int],
    patient: PatientClinicalInput,
    *,
    rule_source_mode: SafetyRuleSourceMode,
    db: Session,
) -> SafetyScreenResponse:
    """Run deterministic DDI & contraindication checks without ML scoring."""
    _enforce_endpoint_leakage_rules(patient, endpoint=None)
    screener, db_rule_count = _resolve_safety_screener(db, rule_source_mode)
    safety_state, _ = _build_safety_state(patient)

    eligible: list[ScreenedCandidateResult] = []
    flagged: list[ScreenedCandidateResult] = []
    unresolved: list[ScreenedCandidateResult] = []

    for rank_idx, ing_id in enumerate(candidate_ingredient_ids, start=1):
        verdict = screener.screen_candidate(
            candidate_ingredient_id=ing_id,
            candidate_rank=rank_idx,
            model_score=0.0,
            patient_state=safety_state,
        )
        verdict["model_score"] = None
        item = ScreenedCandidateResult(**verdict)
        if item.is_eligible:
            eligible.append(item)
        elif item.final_eligibility_decision in ("flagged_excluded_severe", "flagged_caution"):
            flagged.append(item)
        else:
            unresolved.append(item)

    return SafetyScreenResponse(
        screened_at_utc=datetime.now(timezone.utc),
        safety_rule_source=screener.rule_source,
        is_synthetic_rules=screener.is_synthetic_rules,
        safety_db_rule_count=db_rule_count,
        eligible_candidates=eligible,
        flagged_candidates=flagged,
        unresolved_candidates=unresolved,
        clinical_notice=NON_CLINICAL_NOTICE,
    )


def explain_shap_for_patient(
    patient: PatientClinicalInput,
    *,
    task: TaskEndpoint,
    top_k_features: int,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Compute real-time TreeSHAP explanation for LightGBM risk without altering model."""
    _enforce_endpoint_leakage_rules(patient, endpoint=task)
    bundle = registry.get_branch_a(task)
    x_s, _, _ = _prepare_structured_vector(patient, bundle)
    feature_names: list[str] = list(bundle.structured_meta["feature_columns"])

    p_gbm = float(bundle.lgb_model.predict_proba(x_s)[:, 1][0])
    raw_shap = bundle.shap_explainer.shap_values(x_s)
    shap_arr, base_val = _extract_positive_class_shap(
        raw_shap, bundle.shap_explainer.expected_value, 1, len(feature_names)
    )
    row_shap = shap_arr[0]
    order = np.argsort(-np.abs(row_shap), kind="mergesort")
    top_feats = [
        {
            "feature_name": feature_names[idx],
            "standardized_feature_value": float(x_s[0, idx]),
            "shap_value": float(row_shap[idx]),
            "direction": "increases_risk" if row_shap[idx] >= 0 else "decreases_risk",
        }
        for idx in order[:top_k_features].tolist()
    ]
    return {
        "endpoint": task,
        "explainer": "shap.TreeExplainer",
        "predicted_p_gbm": p_gbm,
        "shap_base_value": float(base_val),
        "top_contributing_features": top_feats,
        "is_synthetic": True,
    }


def explain_ig_for_patient(
    patient: PatientClinicalInput,
    *,
    task: TaskEndpoint,
    n_steps: int,
    top_k_tokens: int,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Compute real-time Captum Integrated Gradients without leaking raw clinical notes."""
    _enforce_endpoint_leakage_rules(patient, endpoint=task)
    bundle = registry.get_branch_a(task)
    _, p_text, missing_note, chunk = _encode_bert_note(
        patient, bundle, include_clinical_note=True
    )
    if missing_note or chunk is None:
        return {
            "endpoint": task,
            "explainer": "captum.attr.LayerIntegratedGradients",
            "status": "no_eligible_clinical_notes",
            "predicted_p_text": None,
            "convergence_delta": None,
            "top_attributed_tokens": [],
            "phi_protection": "Raw clinical note text never echoed in API responses.",
            "is_synthetic": True,
        }

    ig_res = compute_chunk_integrated_gradients(
        bundle.bert_classifier,
        bundle.bert_tokenizer,
        chunk,
        n_steps=n_steps,
    )
    ranked = sorted(
        ig_res["merged_tokens"], key=lambda item: -abs(float(item["attribution"]))
    )
    return {
        "endpoint": task,
        "explainer": "captum.attr.LayerIntegratedGradients",
        "status": "attributed",
        "predicted_p_text": p_text,
        "convergence_delta": ig_res["convergence_delta"],
        "top_attributed_tokens": ranked[:top_k_tokens],
        "phi_protection": "Raw clinical note text redacted and omitted from response.",
        "is_synthetic": True,
    }


def explain_gnn_for_patient(
    patient: PatientClinicalInput,
    *,
    target_ingredient_id: int,
    epochs: int,
    top_k_edges: int,
    rule_source_mode: SafetyRuleSourceMode,
    db: Session,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Explain a GraphSAGE+BPR medication score while keeping safety decision invariant."""
    _enforce_endpoint_leakage_rules(patient, endpoint=None)
    b_bundle = registry.get_branch_b()
    payload = b_bundle.payload
    if target_ingredient_id not in payload["medication_vocab"]:
        raise DomainValidationError(
            f"Unknown medication ingredient_id {target_ingredient_id} in trained vocabulary."
        )

    hist_ings = sorted(
        {int(m.ingredient_id) for m in patient.historical_medications if m.ingredient_id is not None}
    )
    diags = [d.icd_code.strip() for d in patient.pre_index_diagnoses if not d.is_billing_code]

    gnn_exp = explain_candidate_for_patient(
        b_bundle.model,
        diagnoses_icd=diags,
        historical_ingredient_ids=hist_ings,
        diagnosis_vocab=payload["diagnosis_vocab"],
        medication_vocab=payload["medication_vocab"],
        medication_catalog=payload["medication_catalog"],
        diag_med_edge_index=payload["diag_med_edge_index"],
        target_ingredient_id=target_ingredient_id,
        patient_age=patient.age_at_admission,
        gender=patient.gender,
        is_age_89_plus=patient.is_age_89_plus,
        cfg=GnnExplainerConfig(epochs=epochs, top_k_edges=top_k_edges, random_seed=42),
    )

    screener, _ = _resolve_safety_screener(db, rule_source_mode)
    safety_state, _ = _build_safety_state(patient)
    safety_verdict = screener.screen_candidate(
        candidate_ingredient_id=target_ingredient_id,
        candidate_rank=1,
        model_score=gnn_exp["original_bpr_score"],
        patient_state=safety_state,
    )
    return {
        "explainer": "HeteroGNNExplainer",
        "model_evidence": gnn_exp,
        "safety_rules": {
            "ddi_status": safety_verdict["ddi_status"],
            "contraindication_status": safety_verdict["contraindication_status"],
            "severity": safety_verdict["severity"],
            "rule_identifiers": safety_verdict["rule_identifiers"],
            "final_eligibility_decision": safety_verdict["final_eligibility_decision"],
            "is_eligible": safety_verdict["is_eligible"],
            "overridden_by_xai": False,
        },
        "missing_information": safety_verdict["missing_clinical_information"],
        "is_synthetic": True,
        "is_synthetic_rules": screener.is_synthetic_rules,
    }


def unified_clinical_decision_support(
    patient: PatientClinicalInput,
    *,
    risk_task: Literal["mortality", "readmission_30d", "both"],
    top_k_medications: int,
    shap_top_k: int,
    ig_n_steps: int,
    gnn_epochs: int,
    rule_source_mode: SafetyRuleSourceMode,
    db: Session,
    registry: ModelRegistry,
    user_id: int | None = None,
    user_role: str | None = None,
) -> UnifiedCdssResponse:
    """Unified CDSS assessment combining risk, meds, deterministic safety, and separated XAI."""
    risk_res = predict_risk_endpoints(
        patient,
        task=risk_task,
        include_clinical_note=True,
        registry=registry,
        user_id=user_id,
        user_role=user_role,
        record_history=False,
    )
    med_res = recommend_medications_with_safety(
        patient, top_k=top_k_medications, rule_source_mode=rule_source_mode, db=db, registry=registry
    )

    risk_xai: dict[str, Any] = {}
    for ep in risk_res.predictions:
        risk_xai[ep] = {
            "structured_shap": explain_shap_for_patient(
                patient, task=ep, top_k_features=shap_top_k, registry=registry
            ),
            "clinical_note_integrated_gradients": explain_ig_for_patient(
                patient, task=ep, n_steps=ig_n_steps, top_k_tokens=15, registry=registry
            ),
        }

    # Explain top candidate (preferring first eligible or first screened candidate)
    target_cand = (
        med_res.eligible_candidates[0]
        if med_res.eligible_candidates
        else (
            med_res.flagged_candidates[0]
            if med_res.flagged_candidates
            else (med_res.unresolved_candidates[0] if med_res.unresolved_candidates else None)
        )
    )
    med_xai: dict[str, Any] = {}
    if target_cand is not None and target_cand.candidate_ingredient_id is not None:
        med_xai = explain_gnn_for_patient(
            patient,
            target_ingredient_id=target_cand.candidate_ingredient_id,
            epochs=gnn_epochs,
            top_k_edges=8,
            rule_source_mode=rule_source_mode,
            db=db,
            registry=registry,
        )

    combined_warnings = sorted(
        {
            *(
                w
                for ep_out in risk_res.predictions.values()
                for w in ep_out.missing_information_warnings
            ),
            *med_res.missing_information_warnings,
        }
    )

    for ep, ep_out in risk_res.predictions.items():
        append_prediction_history(
            request_type="unified_cdss",
            endpoint=ep,
            p_gbm=ep_out.p_gbm,
            p_text=ep_out.p_text,
            late_fusion_raw_prob=ep_out.late_fusion_raw_prob,
            calibrated_probability=ep_out.calibrated_probability,
            model_version=ep_out.model_version,
            preprocessing_version=ep_out.preprocessing_version,
            feature_schema_hash=ep_out.feature_schema_hash,
            is_synthetic=True,
            missing_warnings_count=len(combined_warnings),
            clinical_notice=NON_CLINICAL_NOTICE,
            user_id=user_id,
            user_role=user_role,
            eligible_candidate_count=len(med_res.eligible_candidates),
            flagged_candidate_count=len(med_res.flagged_candidates),
        )

    return UnifiedCdssResponse(
        output_label=CANDIDATE_OUTPUT_LABEL,
        generated_at_utc=datetime.now(timezone.utc),
        decision_support_disclaimer=NON_CLINICAL_NOTICE,
        is_synthetic=True,
        is_synthetic_rules=med_res.is_synthetic_rules,
        risk_assessment=risk_res.predictions,
        medication_candidates={
            "output_label": med_res.output_label,
            "eligible_candidates": [c.model_dump() for c in med_res.eligible_candidates],
            "flagged_candidates": [c.model_dump() for c in med_res.flagged_candidates],
            "unresolved_candidates": [c.model_dump() for c in med_res.unresolved_candidates],
            "safety_rule_source": med_res.safety_rule_source,
            "is_synthetic_rules": med_res.is_synthetic_rules,
        },
        risk_prediction_explanations=risk_xai,
        medication_ranking_explanations=med_xai,
        missing_information_warnings=combined_warnings,
    )
