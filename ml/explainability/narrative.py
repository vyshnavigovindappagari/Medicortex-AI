"""Deterministic XAI and Medication Decision Support narrative builders.

Generates clear, human-readable explanations strictly from actual model outputs,
attributions, graph relationships, and deterministic safety screening rules.
Never calls external LLMs, never fabricates clinical data or attributions, and
clearly separates prediction explanations, medication ranking evidence, and
independent safety clearance rules.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


STATISTICAL_VS_CAUSAL_NOTE = (
    "Model contribution reflects how inputs shifted this synthetic model's statistical output "
    "and must not be interpreted as clinical causation."
)

CALIBRATION_DISTINCTION_NOTE = (
    "Late-fusion raw probability is the uncalibrated neural fusion score; post-hoc calibration "
    "adjusts this output against held-out validation targets and should not be conflated with raw fusion scores."
)

NO_AUTONOMOUS_PRESCRIBING_NOTICE = (
    "Decision support only: no medication order, prescription, or dosage authorization is "
    "generated automatically. All candidates require independent clinician review."
)

SYNTHETIC_NARRATIVE_DISCLAIMER = (
    "All narratives summarize synthetic development model outputs and illustrative safety "
    "rules for research verification only; not clinically validated."
)


def _format_pct(prob: float | None) -> str:
    if prob is None:
        return "Unavailable"
    return f"{prob * 100.0:.1f}%"


def _endpoint_label(endpoint: str) -> str:
    return "24-hour in-hospital mortality" if endpoint == "mortality" else "30-day hospital readmission"


def _humanize_feature_name(feature_name: str) -> str:
    return describe_clinical_feature(feature_name)["label"]


_CLINICAL_STEM_TERMINOLOGY: dict[str, tuple[str, str, str]] = {
    "heart_rate": ("Heart Rate Measurement", "bpm", "recorded heart rate prior to the prediction landmark"),
    "systolic_bp": ("Systolic Blood Pressure", "mmHg", "recorded systolic arterial/cuff blood pressure"),
    "respiratory_rate": ("Respiratory Rate", "breaths/min", "recorded respiratory frequency prior to prediction"),
    "temperature": ("Body Temperature", "°C", "normalized body temperature measurement"),
    "spo2": ("Oxygen Saturation", "%", "peripheral pulse oximetry saturation level"),
    "creatinine": ("Creatinine Measurement", "mg/dL", "serum creatinine renal filtration marker"),
    "glucose": ("Blood Glucose Measurement", "mg/dL", "serum blood glucose measurement"),
    "sodium": ("Serum Sodium Measurement", "mEq/L", "serum sodium electrolyte concentration"),
    "hematocrit": ("Hematocrit Level", "%", "measured red blood cell volume fraction"),
    "wbc": ("White Blood Cell Count", "K/uL", "circulating leukocyte count"),
    "inr": ("INR Coagulation Ratio", "ratio", "prothrombin time international normalized ratio"),
}

_AGGREGATION_PREFIXES: dict[str, tuple[str, str]] = {
    "last": ("Latest", "most recent pre-index value"),
    "mean": ("Average", "mean of pre-index measurements"),
    "min": ("Minimum", "lowest recorded pre-index value"),
    "max": ("Maximum", "highest recorded pre-index value"),
    "count": ("Measurement Count for", "number of pre-index observations recorded"),
    "missing": ("Missing Status for", "indicator showing whether any pre-index measurement was missing"),
    "out_of_range_count": ("Out-of-Range Count for", "count of values outside reference bounds"),
}

_STATIC_FEATURE_TERMINOLOGY: dict[str, tuple[str, str]] = {
    "age_at_admission": ("Age at Admission (years)", "Patient age at hospital admission (18–89+ de-identified scale)."),
    "icu_stay_count": ("Prior ICU Stay Count", "Number of pre-index intensive care unit stays."),
    "has_icu_stay": ("Prior ICU Stay Indicator", "Whether the patient had an ICU stay prior to the landmark."),
    "gender_is_female": ("Female Sex Indicator", "Binary demographic indicator coded from patient record."),
    "is_age_89_plus_flag": ("Age 89+ De-identification Flag", "Privacy-grouped flag for patients aged 89 years or older."),
    "clinical_note_count": ("Eligible Clinical Note Count", "Count of eligible pre-index clinical progress notes."),
    "clinical_note_missing": ("Missing Clinical Note Indicator", "Whether an eligible pre-index clinical note was unavailable."),
    "dx_count_pre_index": ("Pre-Index Diagnosis Count", "Distinct non-billing diagnosis codes recorded before landmark."),
    "rx_count_pre_index": ("Pre-Index Medication Orders", "Total pre-index medication entries on record."),
    "rx_historical_count_pre_index": ("Historical Medication Exposure Count", "Prior outpatient/historical medication exposures."),
    "dx_has_chf": ("Heart Failure History Indicator", "Pre-index diagnosis codes matching heart failure prefixes (428 / I50)."),
    "dx_has_afib": ("Atrial Fibrillation History Indicator", "Pre-index diagnosis codes matching atrial fibrillation (42731 / I48)."),
    "dx_has_diabetes": ("Diabetes History Indicator", "Pre-index diagnosis codes matching diabetes prefixes (250 / E10 / E11)."),
    "dx_has_hypertension": ("Hypertension History Indicator", "Pre-index diagnosis codes matching hypertension (401 / I10)."),
    "dx_has_ckd": ("Chronic Kidney Disease Indicator", "Pre-index diagnosis codes matching chronic kidney disease (585 / N18)."),
    "dx_has_pneumonia": ("Pneumonia History Indicator", "Pre-index diagnosis codes matching pneumonia prefixes (486 / J18)."),
}


def describe_clinical_feature(feature_name: str) -> dict[str, str]:
    """Map technical pipeline feature columns into understandable labels and descriptions."""
    raw = str(feature_name or "").strip()
    if raw in _STATIC_FEATURE_TERMINOLOGY:
        label, desc = _STATIC_FEATURE_TERMINOLOGY[raw]
        return {"feature_name": raw, "label": label, "description": desc}

    for suffix, (prefix_word, agg_desc) in _AGGREGATION_PREFIXES.items():
        token = f"_{suffix}"
        if raw.endswith(token):
            stem = raw[: -len(token)]
            if stem in _CLINICAL_STEM_TERMINOLOGY:
                stem_label, unit, stem_desc = _CLINICAL_STEM_TERMINOLOGY[stem]
                unit_suffix = "" if suffix in ("count", "missing", "out_of_range_count") else f" ({unit})"
                return {
                    "feature_name": raw,
                    "label": f"{prefix_word} {stem_label}{unit_suffix}",
                    "description": f"Represents the {agg_desc} of {stem_desc}.",
                }

    fallback_label = " ".join(part.capitalize() for part in raw.replace("-", "_").split("_") if part)
    return {
        "feature_name": raw,
        "label": fallback_label or raw,
        "description": "Preprocessed pre-index input feature evaluated by the structured risk model.",
    }


def build_shap_narrative(
    *,
    endpoint: str,
    predicted_p_gbm: float | None,
    shap_base_value: float | None,
    top_contributing_features: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build deterministic LightGBM + SHAP explanation narrative with readable feature details."""
    if not top_contributing_features:
        reason = "No SHAP feature attributions were produced for the structured risk inputs."
        return {
            "available": False,
            "summary": f"Explanation unavailable: {reason}",
            "unavailable_reason": reason,
            "positive_drivers": [],
            "negative_drivers": [],
            "feature_explanations": [],
            "evidence_vs_causation_note": STATISTICAL_VS_CAUSAL_NOTE,
        }

    pos = [f for f in top_contributing_features if float(f.get("shap_value", 0.0)) > 0]
    neg = [f for f in top_contributing_features if float(f.get("shap_value", 0.0)) < 0]
    pos_sorted = sorted(pos, key=lambda x: -float(x.get("shap_value", 0.0)))
    neg_sorted = sorted(neg, key=lambda x: float(x.get("shap_value", 0.0)))
    total_abs_shap = sum(abs(float(f.get("shap_value", 0.0))) for f in top_contributing_features) or 1.0

    top_pos_text = (
        ", ".join(
            f"{_humanize_feature_name(str(item['feature_name']))} (+{float(item['shap_value']):.3f})"
            for item in pos_sorted[:3]
        )
        if pos_sorted
        else "no strong upward structured drivers"
    )
    top_neg_text = (
        ", ".join(
            f"{_humanize_feature_name(str(item['feature_name']))} ({float(item['shap_value']):.3f})"
            for item in neg_sorted[:3]
        )
        if neg_sorted
        else "no strong downward structured drivers"
    )

    ep_label = _endpoint_label(endpoint)
    prob_str = _format_pct(predicted_p_gbm)
    base_str = f"{float(shap_base_value):.3f}" if shap_base_value is not None else "N/A"
    summary = (
        f"For {ep_label}, the structured LightGBM model output is {prob_str} "
        f"(training log-odds baseline {base_str}). "
        f"Features pushing the model output higher include {top_pos_text}; "
        f"features pulling the output lower include {top_neg_text}. "
        f"{STATISTICAL_VS_CAUSAL_NOTE}"
    )

    feature_explanations: list[dict[str, Any]] = []
    for item in top_contributing_features:
        fname = str(item["feature_name"])
        sval = float(item.get("shap_value", 0.0))
        meta = describe_clinical_feature(fname)
        rel_pct = (abs(sval) / total_abs_shap) * 100.0
        direction_phrase = "increased the model risk output" if sval >= 0 else "decreased the model risk output"
        feature_explanations.append(
            {
                "feature_name": fname,
                "readable_label": meta["label"],
                "what_it_represents": meta["description"],
                "impact_summary": f"{direction_phrase.capitalize()} (SHAP {sval:+.3f}, {rel_pct:.1f}% of displayed attribution magnitude).",
                "limitation": "Reflects correlation in synthetic training data rather than independent clinical causation.",
                "shap_value": sval,
                "relative_contribution_pct": round(rel_pct, 1),
            }
        )

    return {
        "available": True,
        "summary": summary,
        "unavailable_reason": None,
        "positive_drivers": [
            {
                "feature_name": str(item["feature_name"]),
                "label": _humanize_feature_name(str(item["feature_name"])),
                "shap_value": float(item["shap_value"]),
                "standardized_feature_value": item.get("standardized_feature_value"),
            }
            for item in pos_sorted[:5]
        ],
        "negative_drivers": [
            {
                "feature_name": str(item["feature_name"]),
                "label": _humanize_feature_name(str(item["feature_name"])),
                "shap_value": float(item["shap_value"]),
                "standardized_feature_value": item.get("standardized_feature_value"),
            }
            for item in neg_sorted[:5]
        ],
        "feature_explanations": feature_explanations,
        "evidence_vs_causation_note": STATISTICAL_VS_CAUSAL_NOTE,
    }


def build_integrated_gradients_narrative(
    *,
    endpoint: str,
    status: str,
    predicted_p_text: float | None,
    top_attributed_tokens: Sequence[Mapping[str, Any]],
    convergence_delta: float | None,
) -> dict[str, Any]:
    """Build deterministic Bio_ClinicalBERT + Integrated Gradients token narrative."""
    if status != "attributed" or predicted_p_text is None or not top_attributed_tokens:
        if status == "no_eligible_clinical_notes":
            reason = (
                "No eligible pre-index clinical note was provided (or note failed temporal/discharge gating)."
            )
        else:
            reason = f"Token-level Integrated Gradients attributions are unavailable (status={status})."
        return {
            "available": False,
            "summary": f"Explanation unavailable: {reason}",
            "unavailable_reason": reason,
            "positive_tokens": [],
            "negative_tokens": [],
            "evidence_vs_causation_note": STATISTICAL_VS_CAUSAL_NOTE,
        }

    pos = [t for t in top_attributed_tokens if float(t.get("attribution", 0.0)) > 0]
    neg = [t for t in top_attributed_tokens if float(t.get("attribution", 0.0)) < 0]
    pos_sorted = sorted(pos, key=lambda x: -float(x.get("attribution", 0.0)))
    neg_sorted = sorted(neg, key=lambda x: float(x.get("attribution", 0.0)))

    pos_desc = (
        ", ".join(f"'{item['token']}' (+{float(item['attribution']):.3f})" for item in pos_sorted[:4])
        if pos_sorted
        else "none among top tokens"
    )
    neg_desc = (
        ", ".join(f"'{item['token']}' ({float(item['attribution']):.3f})" for item in neg_sorted[:4])
        if neg_sorted
        else "none among top tokens"
    )
    delta_note = (
        f" Approximation convergence delta was {float(convergence_delta):.5f}."
        if convergence_delta is not None
        else ""
    )

    summary = (
        f"From the eligible pre-index clinical note tokens, Bio_ClinicalBERT estimated a text-branch "
        f"risk signal of {_format_pct(predicted_p_text)} for {_endpoint_label(endpoint)}. "
        f"Observed tokens increasing text risk score: {pos_desc}; "
        f"observed tokens decreasing text risk score: {neg_desc}.{delta_note} "
        f"Raw note prose is redacted and omitted for privacy."
    )

    return {
        "available": True,
        "summary": summary,
        "unavailable_reason": None,
        "positive_tokens": [
            {"token": str(t["token"]), "attribution": float(t["attribution"])}
            for t in pos_sorted[:6]
        ],
        "negative_tokens": [
            {"token": str(t["token"]), "attribution": float(t["attribution"])}
            for t in neg_sorted[:6]
        ],
        "evidence_vs_causation_note": STATISTICAL_VS_CAUSAL_NOTE,
    }


def build_late_fusion_explanation(
    *,
    endpoint: str,
    p_gbm: float,
    p_text: float | None,
    late_fusion_raw_prob: float,
    calibrated_probability: float,
    calibration_method: str,
    calibration_status: str,
    missing_note_fallback_used: bool,
) -> dict[str, Any]:
    """Build deterministic narrative explaining structured vs text branch and calibration step."""
    ep_label = _endpoint_label(endpoint)
    cal_shift = float(calibrated_probability) - float(late_fusion_raw_prob)
    shift_dir = (
        f"adjusted upward by {cal_shift * 100.0:+.1f} percentage points"
        if cal_shift > 0.002
        else (
            f"adjusted downward by {cal_shift * 100.0:+.1f} percentage points"
            if cal_shift < -0.002
            else "aligned closely with the raw fusion score"
        )
    )

    if p_text is not None and not missing_note_fallback_used:
        branch_diff = float(p_gbm) - float(p_text)
        if abs(branch_diff) < 0.03:
            dominant = "balanced_structured_and_text"
            branch_sentence = (
                f"For {ep_label}, structured clinical measurements (LightGBM: {_format_pct(p_gbm)}) "
                f"and pre-index clinical note embeddings (Bio_ClinicalBERT: {_format_pct(p_text)}) "
                f"produced closely aligned signals."
            )
        elif branch_diff > 0:
            dominant = "structured_dominant"
            branch_sentence = (
                f"For {ep_label}, the structured clinical branch (LightGBM: {_format_pct(p_gbm)}) "
                f"indicated a higher risk signal than the clinical text branch "
                f"(Bio_ClinicalBERT: {_format_pct(p_text)}, difference {branch_diff * 100.0:+.1f} pp)."
            )
        else:
            dominant = "text_dominant"
            branch_sentence = (
                f"For {ep_label}, the clinical text branch (Bio_ClinicalBERT: {_format_pct(p_text)}) "
                f"indicated a higher risk signal than the structured branch "
                f"(LightGBM: {_format_pct(p_gbm)}, difference {(-branch_diff) * 100.0:+.1f} pp)."
            )
        text_active = True
    else:
        dominant = "structured_only_missing_note_fallback"
        text_active = False
        branch_sentence = (
            f"For {ep_label}, only the structured clinical branch (LightGBM: {_format_pct(p_gbm)}) "
            f"was active because no eligible pre-index clinical note was available (zero text embedding fallback)."
        )

    summary = (
        f"{branch_sentence} The Late-Fusion MLP combined structured features, LightGBM signal, and text embeddings "
        f"into a raw fusion probability of {_format_pct(late_fusion_raw_prob)}. "
        f"Post-hoc {calibration_method} calibration ({calibration_status}) then {shift_dir}, "
        f"producing a calibrated risk estimate of {_format_pct(calibrated_probability)}."
    )

    return {
        "available": True,
        "structured_branch_prob": float(p_gbm),
        "text_branch_prob": float(p_text) if p_text is not None else None,
        "text_branch_active": text_active,
        "dominant_signal": dominant,
        "late_fusion_raw_prob": float(late_fusion_raw_prob),
        "calibrated_probability": float(calibrated_probability),
        "calibration_method": calibration_method,
        "calibration_status": calibration_status,
        "calibration_adjustment": round(cal_shift, 6),
        "summary": summary,
        "calibration_distinction_note": CALIBRATION_DISTINCTION_NOTE,
    }


def _format_edge_label(edge: Mapping[str, Any]) -> str:
    etype = edge.get("edge_type", "")
    if isinstance(etype, (list, tuple)) and len(etype) == 3:
        rel_str = f"{etype[0]} --{etype[1]}--> {etype[2]}"
    else:
        rel_str = str(etype)
    src = str(edge.get("source", ""))
    dst = str(edge.get("target", ""))
    imp = edge.get("importance")
    imp_str = f" (mask weight {float(imp):.2f})" if imp is not None else ""
    return f"{src} -> {dst} [{rel_str}]{imp_str}"


def build_gnn_narrative(
    *,
    target_ingredient_name: str,
    target_ingredient_id: int | None,
    bpr_score: float | None,
    top_graph_relationships: Sequence[Mapping[str, Any]],
    patient_feature_importances: Sequence[Mapping[str, Any]],
    safety_rules: Mapping[str, Any] | None = None,
    top_edge_deletion_abs_delta: float | None = None,
) -> dict[str, Any]:
    """Build deterministic readable explanation for GraphSAGE+BPR GNNExplainer output."""
    if not top_graph_relationships and not patient_feature_importances:
        reason = "No heterogeneous graph relationships or patient node attributions were available."
        return {
            "available": False,
            "summary": f"Explanation unavailable: {reason}",
            "unavailable_reason": reason,
            "key_relationships": [],
            "safety_independence_note": (
                "Graph explanations describe BPR ranking affinity only and never override deterministic safety rules."
            ),
        }

    rel_lines = [_format_edge_label(edge) for edge in list(top_graph_relationships)[:4]]
    top_feat = (
        max(patient_feature_importances, key=lambda x: float(x.get("importance", 0.0)))
        if patient_feature_importances
        else None
    )
    score_str = f"{float(bpr_score):.3f}" if bpr_score is not None else "N/A"
    id_str = f" (ID {target_ingredient_id})" if target_ingredient_id is not None else ""

    rel_clause = (
        "Most influential graph paths: " + "; ".join(rel_lines) + "."
        if rel_lines
        else "No patient-diagnosis or medication-history graph edges matched the trained vocabulary; "
        "score relied on patient attributes and baseline medication embeddings."
    )
    feat_clause = (
        f" Top patient node attribute weight: {top_feat['feature_name']} ({float(top_feat['importance']):.2f})."
        if top_feat is not None
        else ""
    )
    drop_clause = (
        f" Removing the top 3 edges shifted the BPR ranking score by {float(top_edge_deletion_abs_delta):.3f}."
        if top_edge_deletion_abs_delta is not None
        else ""
    )

    safety_decision = (
        str(safety_rules.get("final_eligibility_decision", "unknown"))
        if safety_rules
        else "unknown"
    )
    safety_clause = (
        f" Deterministic safety status remains '{safety_decision}' and cannot be overridden by model ranking explanations."
    )

    summary = (
        f"GraphSAGE+BPR assigned candidate '{target_ingredient_name}'{id_str} an uncalibrated ranking score of "
        f"{score_str}. {rel_clause}{feat_clause}{drop_clause}{safety_clause}"
    )
    return {
        "available": True,
        "summary": summary,
        "unavailable_reason": None,
        "key_relationships": rel_lines,
        "safety_independence_note": (
            "Graph ranking score indicates structural affinity only; DDI and contraindication rules control eligibility independently."
        ),
    }


def build_candidate_recommendation_and_safety_details(
    *,
    verdict: Mapping[str, Any],
    graph_drivers: Mapping[str, Any] | None = None,
    ranking_performed: bool = True,
) -> dict[str, Any]:
    """Attach plain-language ranking reasons, safety explanation, and review status to a screened candidate."""
    cand_name = str(verdict.get("candidate_ingredient_name") or f"ingredient_{verdict.get('candidate_ingredient_id')}")
    cand_id = verdict.get("candidate_ingredient_id")
    rank_pos = int(verdict.get("candidate_rank", 0))
    model_score = verdict.get("model_score")
    decision = str(verdict.get("final_eligibility_decision", "unresolved"))
    rule_ids = list(verdict.get("rule_identifiers") or [])
    interacting = list(verdict.get("interacting_ingredients") or [])
    raw_explanations = list(verdict.get("explanation") or [])
    missing_info = list(verdict.get("missing_clinical_information") or [])
    rule_source = str(verdict.get("rule_source") or "unknown")
    is_synth_rules = bool(verdict.get("is_synthetic_rules", True))

    reasons: list[str] = []
    supporting_rels: list[dict[str, str]] = []

    if not ranking_performed or model_score is None:
        ranking_explanation = (
            "Ranking explanation unavailable: direct deterministic safety screening ran without GraphSAGE+BPR scoring."
        )
        ranking_available = False
        explanation_status = "unavailable_direct_screening"
    else:
        diag_links = list((graph_drivers or {}).get("matched_diag_med_links") or [])
        pat_diags = list((graph_drivers or {}).get("matched_diagnoses") or [])
        pat_meds = list((graph_drivers or {}).get("matched_historical_medications") or [])
        unmapped_diags = list((graph_drivers or {}).get("unmapped_diagnoses") or [])

        for link in diag_links[:4]:
            reasons.append(
                f"Relevant diagnosis-to-medication graph association linked recorded ICD diagnosis {link['icd_code']} to {cand_name}."
            )
            supporting_rels.append(
                {
                    "relation": "diagnosis_associated_with_medication",
                    "source": f"diagnosis:{link['icd_code']}",
                    "target": cand_name,
                }
            )
        if not diag_links and pat_diags:
            reasons.append(
                f"Patient pre-index diagnoses ({', '.join(pat_diags[:3])}) informed the patient graph embedding during GraphSAGE message passing."
            )
            for code in pat_diags[:3]:
                supporting_rels.append(
                    {"relation": "patient_has_diagnosis", "source": "patient", "target": f"diagnosis:{code}"}
                )
        if pat_meds:
            med_names = ", ".join(str(m["ingredient_name"]) for m in pat_meds[:3])
            reasons.append(
                f"Available historical/active medication context ({med_names}) contributed to GraphSAGE neighborhood encoding."
            )
            for m in pat_meds[:3]:
                supporting_rels.append(
                    {
                        "relation": "patient_received_medication",
                        "source": "patient",
                        "target": str(m["ingredient_name"]),
                    }
                )

        if reasons:
            ranking_available = True
            explanation_status = "available"
            reasons.append(
                "The displayed score reflects GraphSAGE + BPR model ranking evidence, not a probability of treatment success."
            )
            ranking_explanation = (
                f"Ranked #{rank_pos} using the GraphSAGE + BPR model (score {float(model_score):.3f}). "
                + " ".join(reasons)
            )
        else:
            ranking_available = False
            explanation_status = "baseline_embedding_only"
            unmapped_note = (
                f" Unmapped ICD code(s): {', '.join(unmapped_diags[:3])}."
                if unmapped_diags
                else ""
            )
            ranking_explanation = (
                f"Ranked #{rank_pos} using the GraphSAGE + BPR model (score {float(model_score):.3f}) from patient demographic attributes "
                f"and baseline trained embeddings; no pre-index diagnoses or historical medications matched the trained graph vocabulary.{unmapped_note} "
                f"This score represents model ranking evidence, not a probability of treatment success."
            )
            reasons.append(ranking_explanation)

    source_desc = (
        f"synthetic safety reference CSV fixtures ({rule_source})"
        if is_synth_rules
        else (
            "no safety data source available"
            if rule_source == "unavailable"
            else f"PostgreSQL safety rules ({rule_source})"
        )
    )

    if decision == "eligible":
        review_status = "Eligible for Clinician Review (No Rule Triggered in Screening Data)"
        safety_summary = (
            f"No configured safety rule was triggered for '{cand_name}' (ID {cand_id}) using {source_desc}. "
            f"This is not proof of clinical safety; independent clinician verification of allergies, dosing, and organ function remains required."
        )
    elif decision == "flagged_excluded_severe":
        review_status = "Flagged — Excluded Due to Severe Safety Rule"
        rules_str = ", ".join(rule_ids) if rule_ids else "unspecified rule"
        interact_str = f" Interacting active agent(s): {', '.join(interacting)}." if interacting else ""
        details = "; ".join(raw_explanations[:2]) if raw_explanations else "Severe interaction or contraindication rule triggered."
        safety_summary = (
            f"Flagged severe exclusion for '{cand_name}' under rule(s) [{rules_str}] ({source_desc}). "
            f"{details}{interact_str} Model ranking score never overrides deterministic safety flags."
        )
    elif decision == "flagged_caution":
        review_status = "Flagged Caution — Clinician Risk/Benefit Review Required"
        rules_str = ", ".join(rule_ids) if rule_ids else "unspecified caution rule"
        details = "; ".join(raw_explanations[:2]) if raw_explanations else "Caution-level rule triggered."
        safety_summary = (
            f"Flagged caution for '{cand_name}' under rule(s) [{rules_str}] ({source_desc}). {details}"
        )
    else:
        review_status = "Unresolved — Missing Clinical or Reference Data Required"
        missing_str = ", ".join(missing_info) if missing_info else "required safety context (labs, allergies, or active meds)"
        safety_summary = (
            f"Safety clearance unresolved for '{cand_name}' ({source_desc}) because required clinical "
            f"or reference information is missing: {missing_str}. Treat as unverified until missing fields are supplied."
        )

    return {
        "ranking_evidence_available": ranking_available,
        "explanation_status": explanation_status,
        "ranking_explanation": ranking_explanation,
        "recommendation_reasons": reasons,
        "supporting_graph_relationships": supporting_rels,
        "safety_explanation_summary": safety_summary,
        "clinician_review_status": review_status,
    }


def build_clinician_review_summary(
    *,
    eligible_candidates: Sequence[Mapping[str, Any]],
    flagged_candidates: Sequence[Mapping[str, Any]],
    unresolved_candidates: Sequence[Mapping[str, Any]],
    ranking_performed: bool,
) -> dict[str, Any]:
    """Build explicit clinician-review summary panel data for medication decision support."""
    total = len(eligible_candidates) + len(flagged_candidates) + len(unresolved_candidates)
    recommended_for_review = [
        {
            "candidate_ingredient_id": c.get("candidate_ingredient_id"),
            "candidate_ingredient_name": c.get("candidate_ingredient_name"),
            "candidate_rank": c.get("candidate_rank"),
            "model_score": c.get("model_score"),
            "clinician_review_status": c.get("clinician_review_status"),
        }
        for c in eligible_candidates
    ]

    safety_concerns: list[str] = []
    for c in flagged_candidates:
        name = c.get("candidate_ingredient_name") or f"ID {c.get('candidate_ingredient_id')}"
        rules = ", ".join(c.get("rule_identifiers") or []) or "safety rule"
        sev = c.get("severity") or "flagged"
        safety_concerns.append(f"{name}: {sev} ({rules}) — {c.get('safety_explanation_summary', '')}")
    for c in unresolved_candidates:
        name = c.get("candidate_ingredient_name") or f"ID {c.get('candidate_ingredient_id')}"
        missing = ", ".join(c.get("missing_clinical_information") or []) or "missing safety inputs"
        safety_concerns.append(f"{name}: unresolved pending {missing}.")

    if total == 0:
        review_status = "No medication candidates evaluated."
        guidance = "Provide valid diagnoses/historical medications or candidate ingredient IDs to perform screening."
    elif not eligible_candidates:
        review_status = (
            f"0 eligible candidates; {len(flagged_candidates)} flagged and "
            f"{len(unresolved_candidates)} unresolved requiring clinician resolution."
        )
        guidance = (
            "No candidate cleared deterministic screening without flags or missing clinical data. "
            "Review flagged interactions/contraindications or supply missing laboratory/allergy fields."
        )
    else:
        review_status = (
            f"{len(eligible_candidates)} candidate(s) eligible for clinician review; "
            f"{len(flagged_candidates)} flagged; {len(unresolved_candidates)} unresolved."
        )
        mode_note = (
            "Ranked candidates reflect structural graph affinity alongside safety screening."
            if ranking_performed
            else "Direct safety screening completed without ML ranking."
        )
        guidance = (
            f"{mode_note} Clinician must verify dosing, patient allergies, renal/hepatic labs, and current active orders."
        )

    return {
        "total_candidates_reviewed": total,
        "eligible_count": len(eligible_candidates),
        "flagged_count": len(flagged_candidates),
        "unresolved_count": len(unresolved_candidates),
        "recommended_for_review": recommended_for_review,
        "safety_concerns": safety_concerns,
        "review_status": review_status,
        "review_guidance": guidance,
        "no_autonomous_prescribing_notice": NO_AUTONOMOUS_PRESCRIBING_NOTICE,
    }


def build_unified_xai_narrative(
    *,
    risk_assessment: Mapping[str, Mapping[str, Any]],
    risk_xai: Mapping[str, Mapping[str, Any]],
    medication_candidates: Mapping[str, Any],
    medication_xai: Mapping[str, Any] | None,
    missing_information_warnings: Sequence[str],
    is_synthetic: bool,
) -> dict[str, Any]:
    """Assemble patient-level narrative combining separated risk & medication explanations."""
    risk_summaries: dict[str, str] = {}
    influential_features: list[dict[str, Any]] = []
    important_tokens: list[dict[str, Any]] = []

    for ep, pred in risk_assessment.items():
        ep_xai = risk_xai.get(ep, {})
        shap_block = ep_xai.get("structured_shap", {}) or {}
        ig_block = ep_xai.get("clinical_note_integrated_gradients", {}) or {}

        shap_narr = shap_block.get("narrative") or build_shap_narrative(
            endpoint=ep,
            predicted_p_gbm=shap_block.get("predicted_p_gbm"),
            shap_base_value=shap_block.get("shap_base_value"),
            top_contributing_features=shap_block.get("top_contributing_features", []),
        )
        ig_narr = ig_block.get("narrative") or build_integrated_gradients_narrative(
            endpoint=ep,
            status=str(ig_block.get("status", "unavailable")),
            predicted_p_text=ig_block.get("predicted_p_text"),
            top_attributed_tokens=ig_block.get("top_attributed_tokens", []),
            convergence_delta=ig_block.get("convergence_delta"),
        )
        lf_narr = pred.get("late_fusion_explanation") or build_late_fusion_explanation(
            endpoint=ep,
            p_gbm=float(pred.get("p_gbm", 0.0)),
            p_text=pred.get("p_text"),
            late_fusion_raw_prob=float(pred.get("late_fusion_raw_prob", 0.0)),
            calibrated_probability=float(pred.get("calibrated_probability", 0.0)),
            calibration_method=str(pred.get("calibration_method", "unknown")),
            calibration_status=str(pred.get("calibration_status", "unknown")),
            missing_note_fallback_used=bool(pred.get("missing_note_fallback_used", True)),
        )

        risk_summaries[ep] = (
            f"{_endpoint_label(ep)}: calibrated risk {_format_pct(pred.get('calibrated_probability'))} "
            f"(raw late-fusion {_format_pct(pred.get('late_fusion_raw_prob'))}). "
            f"{lf_narr['summary']} SHAP: {shap_narr['summary']} Text IG: {ig_narr['summary']}"
        )

        for feat in (shap_block.get("top_contributing_features") or [])[:5]:
            influential_features.append(
                {
                    "endpoint": ep,
                    "feature_name": feat.get("feature_name"),
                    "shap_value": feat.get("shap_value"),
                    "direction": feat.get("direction"),
                }
            )
        for tok in (ig_block.get("top_attributed_tokens") or [])[:5]:
            important_tokens.append(
                {
                    "endpoint": ep,
                    "token": tok.get("token"),
                    "attribution": tok.get("attribution"),
                    "direction": tok.get("direction"),
                }
            )

    eligible_cnt = len(medication_candidates.get("eligible_candidates") or [])
    flagged_cnt = len(medication_candidates.get("flagged_candidates") or [])
    unresolved_cnt = len(medication_candidates.get("unresolved_candidates") or [])

    relevant_relationships: list[dict[str, Any]] = []
    med_xai_narrative_text = (
        "Medication graph explanation unavailable: no target candidate graph explanation was generated."
    )
    if medication_xai and medication_xai.get("model_evidence"):
        me = medication_xai["model_evidence"]
        gnn_narr = medication_xai.get("narrative") or build_gnn_narrative(
            target_ingredient_name=str(me.get("target_ingredient_name", "unknown")),
            target_ingredient_id=me.get("target_ingredient_id"),
            bpr_score=me.get("original_bpr_score"),
            top_graph_relationships=me.get("top_graph_relationships", []),
            patient_feature_importances=me.get("patient_feature_importances", []),
            safety_rules=medication_xai.get("safety_rules"),
            top_edge_deletion_abs_delta=me.get("top_edge_deletion_abs_delta"),
        )
        med_xai_narrative_text = gnn_narr["summary"]
        for rel in (me.get("top_graph_relationships") or [])[:6]:
            relevant_relationships.append(dict(rel))

    med_summary = (
        f"Medication decision support screened {eligible_cnt + flagged_cnt + unresolved_cnt} top-ranked "
        f"candidates: {eligible_cnt} eligible for clinician review, {flagged_cnt} flagged by safety rules, "
        f"and {unresolved_cnt} unresolved due to missing clinical data. {med_xai_narrative_text}"
    )

    limitations = [
        f"{len(missing_information_warnings)} missing-information/data-context warning(s) flagged."
        if missing_information_warnings
        else "All requested clinical input sections were present without missing-data warnings.",
        STATISTICAL_VS_CAUSAL_NOTE,
        CALIBRATION_DISTINCTION_NOTE,
        NO_AUTONOMOUS_PRESCRIBING_NOTICE,
    ]
    if is_synthetic:
        limitations.insert(0, SYNTHETIC_NARRATIVE_DISCLAIMER)

    exec_parts = [
        f"Risk assessment evaluated {len(risk_assessment)} clinical endpoint(s): "
        + ", ".join(
            f"{ep}={_format_pct(val.get('calibrated_probability'))}"
            for ep, val in risk_assessment.items()
        )
        + "."
        if risk_assessment
        else "No clinical risk endpoint predictions were included.",
        f"Medication screening identified {eligible_cnt} eligible, {flagged_cnt} flagged, and {unresolved_cnt} unresolved candidate(s) for clinician review.",
    ]

    return {
        "executive_summary": " ".join(exec_parts),
        "prediction_explanations_summary": risk_summaries,
        "medication_ranking_summary": med_summary,
        "most_influential_features": influential_features,
        "important_text_tokens": important_tokens,
        "relevant_graph_relationships": relevant_relationships,
        "limitations_and_uncertainty": limitations,
        "synthetic_disclaimer": SYNTHETIC_NARRATIVE_DISCLAIMER if is_synthetic else None,
    }
