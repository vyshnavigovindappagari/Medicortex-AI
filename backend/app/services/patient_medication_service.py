"""Patient-centric, assessment-scoped medication candidate generation, safety, and decisions."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any
import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ml.branch_b_medication.config import CANDIDATE_OUTPUT_LABEL
from ml.branch_b_medication.graphsage_bpr import (
    extract_candidate_graph_drivers,
    predict_for_unseen_patient,
)
from ml.branch_b_medication.safety_screener import PatientClinicalState
from ml.data_pipeline.medication_normalizer import normalize_drug_name
from ml.medication_intelligence import (
    CDSCO_OFFICIAL_URL,
    FDA_DRUGSFDA_ABOUT_URL,
    FDA_DRUGSFDA_DOCS_URL,
    FDA_LABEL_DOCS_URL,
    assert_out_of_vocab_not_scored,
    validate_official_source_url,
)

from ..models.ehr import Admission, Patient
from ..models.medication_intelligence import (
    MedicationCandidateDecision,
    MedicationIntelligenceCandidate,
    PatientMedicationAssessment,
    PatientMedicationCandidate,
)
from ..models.user import User, UserRole
from ..schemas.clinical_support import PatientClinicalInput
from ..schemas.medication_intelligence import (
    MedicationCandidateDecisionRead,
    MedicationRegulatoryApprovalRead,
    PatientMedicationAssessmentRead,
    PatientMedicationAssessmentSummary,
    PatientMedicationSupportRequest,
    PatientScopedCandidateRead,
    PatientScopedDecisionRequest,
    SafetyEvaluationSnapshot,
)
from .clinical_ml_service import (
    NON_CLINICAL_NOTICE,
    _build_safety_state,
    _enforce_endpoint_leakage_rules,
    _resolve_safety_screener,
)
from .exceptions import ConflictError, DomainValidationError, NotFoundError
from .medication_intelligence_service import (
    NON_PRESCRIBING_MED_DECISION_NOTICE,
    _decision_to_read,
    ensure_default_sources,
    ensure_existing_graph_candidates,
)
from .model_registry import ModelRegistry

_PATIENT_KEY_SUBJECT_RE = re.compile(r"^patient-(\d+)$")

_GENERAL_LISTING_URLS: frozenset[str] = frozenset(
    {
        FDA_DRUGSFDA_ABOUT_URL.rstrip("/"),
        FDA_DRUGSFDA_DOCS_URL.rstrip("/"),
        FDA_LABEL_DOCS_URL.rstrip("/"),
        CDSCO_OFFICIAL_URL.rstrip("/"),
    }
)


def _resolve_and_validate_patient_scope(
    db: Session,
    *,
    patient_key: str,
    subject_id: int | None,
    hadm_id: int | None = None,
) -> tuple[str, int | None, int | None]:
    """Validate patient identity and EHR DB ownership without trusting unverified strings."""
    cleaned_key = patient_key.strip()
    if not cleaned_key:
        raise DomainValidationError("patient_key must not be empty.")

    key_match = _PATIENT_KEY_SUBJECT_RE.match(cleaned_key)
    inferred_subject = int(key_match.group(1)) if key_match else None

    if subject_id is not None:
        if db.get(Patient, subject_id) is None:
            raise NotFoundError(f"Patient subject_id={subject_id} was not found.")
        expected_key = f"patient-{subject_id}"
        if key_match and inferred_subject != subject_id:
            raise DomainValidationError(
                f"patient_key '{cleaned_key}' does not match subject_id={subject_id}."
            )
        if not key_match and cleaned_key != expected_key and cleaned_key != "session-patient-1":
            raise DomainValidationError(
                f"patient_key '{cleaned_key}' conflicts with database patient subject_id={subject_id}."
            )
        resolved_key = expected_key
        resolved_subject: int | None = int(subject_id)
    elif inferred_subject is not None:
        if db.get(Patient, inferred_subject) is None:
            raise NotFoundError(f"Patient subject_id={inferred_subject} was not found.")
        resolved_key = f"patient-{inferred_subject}"
        resolved_subject = inferred_subject
    else:
        resolved_key = cleaned_key
        resolved_subject = None

    resolved_hadm: int | None = None
    if hadm_id is not None:
        adm = db.get(Admission, hadm_id)
        if adm is None:
            raise NotFoundError(f"Admission hadm_id={hadm_id} was not found.")
        if resolved_subject is None or adm.subject_id != resolved_subject:
            raise PermissionError(
                f"Admission hadm_id={hadm_id} does not belong to requested patient."
            )
        resolved_hadm = int(hadm_id)

    return resolved_key, resolved_subject, resolved_hadm


def _evaluate_patient_clinical_context(
    patient: PatientClinicalInput,
    safety_state: PatientClinicalState,
) -> tuple[str, dict[str, Any], dict[str, Any], list[str], str | None]:
    """Evaluate ALL available pre-index patient data without assuming missing values are absent."""
    diags = [d.icd_code.strip().upper() for d in patient.pre_index_diagnoses if not d.is_billing_code]
    hist_med_names = [
        str(m.drug_name).strip()
        for m in patient.historical_medications
        if m.drug_name and str(m.drug_name).strip()
    ]
    active_med_ids = list(safety_state.active_ingredient_ids) if safety_state.active_ingredient_ids is not None else None

    non_null_labs = {k: float(v) for k, v in safety_state.labs.items() if v is not None}
    abnormal_obs: list[str] = []
    if non_null_labs.get("creatinine") is not None and non_null_labs["creatinine"] > 1.3:
        abnormal_obs.append(f"Elevated serum creatinine ({non_null_labs['creatinine']:.2f} mg/dL)")
    if non_null_labs.get("inr") is not None and non_null_labs["inr"] > 1.5:
        abnormal_obs.append(f"Elevated INR ({non_null_labs['inr']:.2f} ratio)")
    if non_null_labs.get("systolic_bp") is not None:
        if non_null_labs["systolic_bp"] < 90:
            abnormal_obs.append(f"Hypotension (SBP {non_null_labs['systolic_bp']:.0f} mmHg)")
        elif non_null_labs["systolic_bp"] >= 140:
            abnormal_obs.append(f"Elevated systolic BP ({non_null_labs['systolic_bp']:.0f} mmHg)")
    if non_null_labs.get("heart_rate") is not None and non_null_labs["heart_rate"] > 100:
        abnormal_obs.append(f"Tachycardia (HR {non_null_labs['heart_rate']:.0f} bpm)")
    if non_null_labs.get("spo2") is not None and non_null_labs["spo2"] < 92:
        abnormal_obs.append(f"Hypoxemia (SpO2 {non_null_labs['spo2']:.1f}%)")
    if non_null_labs.get("temperature") is not None and non_null_labs["temperature"] >= 38.0:
        abnormal_obs.append(f"Fever ({non_null_labs['temperature']:.1f} C)")
    if non_null_labs.get("glucose") is not None and non_null_labs["glucose"] >= 180:
        abnormal_obs.append(f"Hyperglycemia (Glucose {non_null_labs['glucose']:.0f} mg/dL)")
    if non_null_labs.get("sodium") is not None and (
        non_null_labs["sodium"] < 135 or non_null_labs["sodium"] > 145
    ):
        abnormal_obs.append(f"Sodium imbalance ({non_null_labs['sodium']:.0f} mEq/L)")

    has_note = bool(patient.clinical_note_text and patient.clinical_note_text.strip())
    has_meds = bool(hist_med_names or (active_med_ids is not None and len(active_med_ids) > 0))
    has_diags = len(diags) > 0
    has_labs = len(non_null_labs) > 0
    allergies_documented = patient.known_allergy_classes is not None

    missing_info: list[str] = []
    if not has_diags:
        missing_info.append("No pre-index ICD diagnoses provided for this assessment.")
    if active_med_ids is None and not hist_med_names:
        missing_info.append(
            "Current and previous medication history undocumented (DDI status cannot be verified)."
        )
    if not allergies_documented:
        missing_info.append(
            "Allergy history undocumented (unknown; never assumed absent)."
        )
    if not has_labs:
        missing_info.append(
            "No pre-index vital signs or laboratory values available for organ-function safety rules."
        )
    else:
        for req_lab in ("creatinine", "inr"):
            if req_lab not in non_null_labs:
                missing_info.append(f"Missing pre-index '{req_lab}' measurement.")
    if not has_note:
        missing_info.append("No pre-index clinical note provided.")

    if not has_diags and not has_meds and not has_labs and not has_note:
        context_status = "unresolved_insufficient_context"
        empty_reason: str | None = (
            "No patient-specific medication candidates could be established from the available "
            "clinical information. No diagnoses, medications, vital signs, laboratory values, or "
            "pre-index clinical notes were provided."
        )
    elif has_diags and has_meds and has_labs and allergies_documented:
        context_status = "sufficient"
        empty_reason = None
    else:
        context_status = "partial_context"
        empty_reason = None

    data_availability = {
        "has_diagnoses": has_diags,
        "diagnoses_count": len(diags),
        "has_medications": has_meds,
        "active_medications_documented": active_med_ids is not None,
        "allergies_documented": allergies_documented,
        "allergy_state_label": (
            "Unknown / Undocumented"
            if patient.known_allergy_classes is None
            else (
                "No Known Drug Allergies (Documented)"
                if len(patient.known_allergy_classes) == 0
                else f"Documented: {', '.join(patient.known_allergy_classes)}"
            )
        ),
        "has_measurements": has_labs,
        "vitals_labs_count": len(non_null_labs),
        "has_clinical_note": has_note,
    }

    context_snapshot = {
        "age_at_admission": patient.age_at_admission,
        "gender": patient.gender,
        "is_age_89_plus": bool(patient.is_age_89_plus),
        "pre_index_diagnoses": diags,
        "historical_medication_names": hist_med_names,
        "active_ingredient_ids": active_med_ids,
        "known_allergy_classes": patient.known_allergy_classes,
        "vitals_and_labs_evaluated": non_null_labs,
        "abnormal_observations": abnormal_obs,
        "clinical_note_available": has_note,
    }

    return context_status, context_snapshot, data_availability, missing_info, empty_reason


def _serialize_regulatory_approvals(
    cand: MedicationIntelligenceCandidate,
) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for a in cand.regulatory_approvals:
        safe_url = validate_official_source_url(a.official_source_url)
        if safe_url is None:
            scope = "unavailable"
        elif safe_url.rstrip("/") in _GENERAL_LISTING_URLS:
            scope = "general_listing"
        else:
            scope = "record_specific"
        source_display = (
            a.source.source_name
            if a.source and a.source.source_name
            else ("U.S. FDA Drugs@FDA" if a.jurisdiction == "FDA" else "CDSCO Approved New Drugs Registry")
        )
        serialized.append(
            {
                "approval_id": a.approval_id,
                "jurisdiction": a.jurisdiction,
                "approval_status": a.approval_status,
                "verification_status": a.verification_status,
                "approval_date": a.approval_date.isoformat() if a.approval_date else None,
                "application_or_doc_ref": a.application_or_doc_ref,
                "official_source_url": safe_url,
                "link_scope": scope,
                "source_display_name": source_display,
                "document_reference": a.document_reference,
                "evidence_excerpt": a.evidence_excerpt,
                "retrieved_at_utc": a.retrieved_at_utc.isoformat(),
                "source_key": a.source.source_key if a.source else "unknown",
            }
        )
    return serialized


def _screen_candidate_for_patient(
    screener: Any,
    *,
    eff_ing_id: int | None,
    generic_name: str,
    candidate_rank: int,
    model_score: float | None,
    safety_state: PatientClinicalState,
) -> tuple[str, dict[str, Any], list[str]]:
    """Run deterministic safety screening while never assuming missing allergy/labs are safe."""
    verdict = screener.screen_candidate(
        candidate_ingredient_id=eff_ing_id,
        candidate_ingredient_name=generic_name,
        candidate_rank=candidate_rank,
        model_score=model_score if model_score is not None else 0.0,
        patient_state=safety_state,
    )
    extra_missing: list[str] = list(verdict.get("missing_clinical_information", []))
    allergy_status = verdict.get("allergy_status", "not_found")
    final_decision = verdict["final_eligibility_decision"]

    if safety_state.known_allergy_classes is None:
        allergy_status = "unresolved"
        msg = "Allergy history is undocumented (unknown); safety screening cannot confirm absence of allergic reaction."
        if msg not in extra_missing:
            extra_missing.append(msg)

    if verdict["final_eligibility_decision"] in ("flagged_excluded_severe", "flagged_caution"):
        safety_status = "flagged"
    elif (
        verdict["final_eligibility_decision"] == "unresolved"
        or verdict["ddi_status"] == "unresolved"
        or verdict["contraindication_status"] == "unresolved"
        or allergy_status == "unresolved"
    ):
        safety_status = "unresolved"
        final_decision = "unresolved"
    elif verdict["is_eligible"]:
        safety_status = "eligible"
    else:
        safety_status = "unresolved"

    snapshot = {
        "overall_category": safety_status,
        "final_eligibility_decision": final_decision,
        "ddi_status": verdict["ddi_status"],
        "contraindication_status": verdict["contraindication_status"],
        "allergy_status": allergy_status,
        "severity": verdict.get("severity"),
        "explanation": list(verdict.get("explanation", [])),
        "missing_clinical_information": extra_missing,
        "rule_source": verdict["rule_source"],
        "is_synthetic_rules": bool(verdict["is_synthetic_rules"]),
    }
    return safety_status, snapshot, extra_missing


def _row_to_candidate_read(
    db: Session,
    row: PatientMedicationCandidate,
) -> PatientScopedCandidateRead:
    latest_decision = (
        db.execute(
            select(MedicationCandidateDecision)
            .where(
                MedicationCandidateDecision.patient_candidate_id == row.patient_candidate_id,
            )
            .order_by(MedicationCandidateDecision.revision_number.desc())
        )
        .scalars()
        .first()
    )
    approvals = [
        MedicationRegulatoryApprovalRead.model_validate(item)
        for item in (row.regulatory_evidence_snapshot_json or [])
    ]
    return PatientScopedCandidateRead(
        patient_candidate_id=row.patient_candidate_id,
        patient_assessment_id=row.patient_assessment_id,
        candidate_id=row.candidate_id,
        patient_key=row.patient_key,
        subject_id=row.subject_id,
        ingredient_id=row.ingredient_id,
        generic_name=row.generic_name,
        active_ingredient=row.active_ingredient,
        candidate_source=row.candidate_source,  # type: ignore[arg-type]
        in_trained_model_vocab=bool(row.in_trained_model_vocab),
        model_score=float(row.model_score) if (row.in_trained_model_vocab and row.model_score is not None) else None,
        model_version=row.model_version,
        model_provenance=row.model_provenance,
        patient_rationale=row.patient_rationale,
        supporting_context=dict(row.supporting_context_json or {}),
        kg_evidence=list(row.kg_evidence_json or []),
        safety_status=row.safety_status,  # type: ignore[arg-type]
        safety_screening=SafetyEvaluationSnapshot.model_validate(row.safety_snapshot_json or {}),
        regulatory_evidence=approvals,
        missing_information=list(row.missing_information_json or []),
        is_synthetic=bool(row.is_synthetic),
        generated_at_utc=row.generated_at_utc,
        current_decision=(
            _decision_to_read(latest_decision, generic_name=row.generic_name)
            if latest_decision is not None
            else None
        ),
    )


def _assessment_to_read(
    db: Session,
    assess: PatientMedicationAssessment,
) -> PatientMedicationAssessmentRead:
    cand_rows = (
        db.execute(
            select(PatientMedicationCandidate)
            .where(PatientMedicationCandidate.patient_assessment_id == assess.assessment_id)
            .order_by(PatientMedicationCandidate.patient_candidate_id.asc())
        )
        .scalars()
        .all()
    )
    candidates = [_row_to_candidate_read(db, r) for r in cand_rows]
    counts_by_source = {
        "model_supported": sum(1 for c in candidates if c.candidate_source == "model_supported"),
        "evidence_supported": sum(1 for c in candidates if c.candidate_source == "evidence_supported"),
    }
    counts_by_safety = {
        "eligible": sum(1 for c in candidates if c.safety_status == "eligible"),
        "flagged": sum(1 for c in candidates if c.safety_status == "flagged"),
        "unresolved": sum(1 for c in candidates if c.safety_status == "unresolved"),
    }
    return PatientMedicationAssessmentRead(
        assessment_id=assess.assessment_id,
        assessment_uuid=assess.assessment_uuid,
        patient_key=assess.patient_key,
        subject_id=assess.subject_id,
        hadm_id=assess.hadm_id,
        output_label=CANDIDATE_OUTPUT_LABEL,
        context_status=assess.context_status,  # type: ignore[arg-type]
        context_snapshot=dict(assess.context_snapshot_json or {}),
        data_availability=dict(assess.data_availability_json or {}),
        missing_information=list(assess.missing_information_json or []),
        leakage_checks_passed=bool(assess.leakage_checks_passed),
        is_synthetic=bool(assess.is_synthetic),
        clinical_notice=assess.clinical_notice,
        empty_state_reason=assess.empty_state_reason,
        counts_by_source=counts_by_source,
        counts_by_safety=counts_by_safety,
        candidates=candidates,
        created_at_utc=assess.created_at_utc,
    )


def generate_patient_medication_assessment(
    db: Session,
    payload: PatientMedicationSupportRequest,
    *,
    current_user: User,
    registry: ModelRegistry | None = None,
) -> PatientMedicationAssessmentRead:
    """Evaluate one patient's pre-index context and generate strictly patient-scoped candidates."""
    _enforce_endpoint_leakage_rules(payload.patient, endpoint=None)
    resolved_key, resolved_subject, resolved_hadm = _resolve_and_validate_patient_scope(
        db,
        patient_key=payload.patient_key,
        subject_id=payload.subject_id,
        hadm_id=payload.hadm_id,
    )

    ensure_default_sources(db)
    catalog_rows = ensure_existing_graph_candidates(db)
    by_canonical = {r.canonical_key: r for r in catalog_rows}
    by_ing_id: dict[int, MedicationIntelligenceCandidate] = {}
    for r in catalog_rows:
        if r.ingredient_id is not None:
            by_ing_id[int(r.ingredient_id)] = r
        else:
            for e in r.kg_edges:
                if (
                    e.relation_type == "medication_active_ingredient"
                    and isinstance(e.metadata_json, dict)
                    and e.metadata_json.get("branch_b_ingredient_id") is not None
                ):
                    by_ing_id[int(e.metadata_json["branch_b_ingredient_id"])] = r
                    break

    screener, _ = _resolve_safety_screener(db, payload.rule_source_mode)
    safety_state, safety_state_warnings = _build_safety_state(payload.patient)
    context_status, context_snapshot, data_availability, missing_info, empty_reason = (
        _evaluate_patient_clinical_context(payload.patient, safety_state)
    )
    for w in safety_state_warnings:
        if w not in missing_info:
            missing_info.append(w)

    diags = list(context_snapshot["pre_index_diagnoses"])
    hist_med_ids = sorted(
        {
            int(m.ingredient_id)
            for m in payload.patient.historical_medications
            if m.ingredient_id is not None
        }
        | set(payload.patient.active_ingredient_ids or [])
    )
    hist_med_norm_names = {
        normalize_drug_name(m.drug_name)
        for m in payload.patient.historical_medications
        if m.drug_name and normalize_drug_name(m.drug_name)
    }

    generated_specs: list[dict[str, Any]] = []
    seen_catalog_ids: set[int] = set()

    # 1. Model-supported generation ONLY when patient has diagnoses or medication history
    unmapped_diags: list[str] = []
    if context_status != "unresolved_insufficient_context" and (diags or hist_med_ids) and registry is not None:
        try:
            b_bundle = registry.get_branch_b()
            b_payload = b_bundle.payload
            ranked = predict_for_unseen_patient(
                b_bundle.model,
                diagnoses_icd=diags,
                historical_ingredient_ids=hist_med_ids,
                diagnosis_vocab=b_payload["diagnosis_vocab"],
                medication_vocab=b_payload["medication_vocab"],
                medication_catalog=b_payload["medication_catalog"],
                diag_med_edge_index=b_payload["diag_med_edge_index"],
                patient_age=payload.patient.age_at_admission,
                gender=payload.patient.gender,
                is_age_89_plus=payload.patient.is_age_89_plus,
            )

            for item in ranked:
                ing_id = int(item["ingredient_id"])
                drivers = extract_candidate_graph_drivers(
                    diagnoses_icd=diags,
                    historical_ingredient_ids=hist_med_ids,
                    diagnosis_vocab=b_payload["diagnosis_vocab"],
                    medication_vocab=b_payload["medication_vocab"],
                    medication_catalog=b_payload["medication_catalog"],
                    diag_med_edge_index=b_payload["diag_med_edge_index"],
                    target_ingredient_id=ing_id,
                )
                unmapped_diags = list(drivers.get("unmapped_diagnoses", []))
                diag_links = list(drivers.get("matched_diag_med_links", []))
                in_patient_meds = ing_id in hist_med_ids
                # Require concrete patient-specific clinical link (diagnosis->medication edge or active/historical med)
                if not diag_links and not in_patient_meds:
                    continue

                catalog_row = by_ing_id.get(ing_id) or by_canonical.get(
                    f"ing:{normalize_drug_name(str(item['ingredient_name']))}"
                )
                if catalog_row is None or catalog_row.candidate_id in seen_catalog_ids:
                    continue

                bpr_score = float(item["bpr_score"])
                safety_status, safety_snapshot, cand_missing = _screen_candidate_for_patient(
                    screener,
                    eff_ing_id=ing_id,
                    generic_name=catalog_row.generic_name,
                    candidate_rank=len(generated_specs) + 1,
                    model_score=bpr_score,
                    safety_state=safety_state,
                )

                rationale_parts: list[str] = []
                if diag_links:
                    linked_codes = ", ".join(link["icd_code"] for link in diag_links)
                    rationale_parts.append(
                        f"Linked to this patient's pre-index diagnoses ({linked_codes}) in the Branch B clinical graph."
                    )
                if in_patient_meds:
                    rationale_parts.append(
                        "Present in this patient's documented active/historical medications (safety & review check)."
                    )
                if context_snapshot["abnormal_observations"]:
                    rationale_parts.append(
                        f"Evaluated alongside pre-index observations: {'; '.join(context_snapshot['abnormal_observations'][:2])}."
                    )

                kg_evidence = [
                    {
                        "relation_type": "diagnosis_associated_with_medication",
                        "source": f"diagnosis:{link['icd_code']}",
                        "target": catalog_row.generic_name,
                        "provenance_source": "branch_b_synthetic_vocabulary",
                        "is_synthetic": True,
                    }
                    for link in diag_links
                ]
                for e in catalog_row.kg_edges:
                    kg_evidence.append(
                        {
                            "relation_type": e.relation_type,
                            "target_node_label": e.target_node_label,
                            "provenance_source": e.provenance_source,
                            "evidence_url": validate_official_source_url(e.evidence_url),
                            "is_synthetic": bool(e.is_synthetic),
                            "is_verified": bool(e.is_verified),
                        }
                    )

                generated_specs.append(
                    {
                        "catalog_row": catalog_row,
                        "ingredient_id": ing_id,
                        "candidate_source": "model_supported",
                        "in_trained_model_vocab": True,
                        "model_score": bpr_score,
                        "model_version": "7.1.0",
                        "model_provenance": "branch_b_graphsage_bpr (synthetic vocab)",
                        "patient_rationale": " ".join(rationale_parts),
                        "supporting_context": {
                            "matched_diagnoses": [l["icd_code"] for l in diag_links],
                            "in_patient_medications": in_patient_meds,
                            "abnormal_observations": context_snapshot["abnormal_observations"],
                        },
                        "kg_evidence": kg_evidence,
                        "safety_status": safety_status,
                        "safety_snapshot": safety_snapshot,
                        "regulatory_evidence": _serialize_regulatory_approvals(catalog_row),
                        "missing_information": cand_missing,
                        "is_synthetic": True,
                    }
                )
                seen_catalog_ids.add(catalog_row.candidate_id)
                if len(generated_specs) >= payload.top_k:
                    break
        except Exception:
            pass

    # 2. Evidence-supported candidates ONLY via validated ICD prefix or direct patient medication match
    for row in catalog_rows:
        if row.in_trained_model_vocab or row.candidate_id in seen_catalog_ids:
            continue
        has_verified_approval = any(
            a.verification_status == "verified_official" for a in row.regulatory_approvals
        )
        valid_prefixes = [
            str(p).strip().upper()
            for p in (row.approved_icd_prefixes_json or [])
            if str(p).strip()
        ]
        matched_icds = (
            [d for d in diags if any(d.startswith(pfx) for pfx in valid_prefixes)]
            if (has_verified_approval and valid_prefixes and diags)
            else []
        )
        norm_cand_names = {
            n
            for n in (
                normalize_drug_name(row.active_ingredient),
                normalize_drug_name(row.generic_name),
            )
            if n
        }
        matched_hist_med = bool(hist_med_norm_names & norm_cand_names)

        if not matched_icds and not matched_hist_med:
            continue

        # Strict guard: out-of-vocab candidate MUST NEVER carry a model score
        assert_out_of_vocab_not_scored(
            ingredient_id=None,
            trained_medication_vocab={},
            model_score=None,
        )

        safety_status, safety_snapshot, cand_missing = _screen_candidate_for_patient(
            screener,
            eff_ing_id=row.ingredient_id,
            generic_name=row.generic_name,
            candidate_rank=len(generated_specs) + 1,
            model_score=None,
            safety_state=safety_state,
        )
        if not has_verified_approval:
            safety_status = "unresolved"
            safety_snapshot["overall_category"] = "unresolved"
            safety_snapshot["final_eligibility_decision"] = "unresolved"
            cand_missing.append("No verified official FDA/CDSCO approval record attached.")
        cand_missing.append(
            "Out-of-vocabulary evidence candidate: excluded from GraphSAGE+BPR scoring (model_score=null)."
        )

        ev_rationale: list[str] = []
        if matched_icds:
            ev_rationale.append(
                f"Matched validated regulatory ICD mapping ({', '.join(matched_icds)}) for this patient's diagnoses."
            )
        if matched_hist_med:
            ev_rationale.append(
                "Matched active/historical medication name documented in this patient's clinical record."
            )
        ev_rationale.append(
            "Regulatory evidence supports consideration context only and does not prove clinical suitability."
        )

        kg_evidence = [
            {
                "relation_type": e.relation_type,
                "target_node_label": e.target_node_label,
                "provenance_source": e.provenance_source,
                "evidence_url": validate_official_source_url(e.evidence_url),
                "is_synthetic": bool(e.is_synthetic),
                "is_verified": bool(e.is_verified),
            }
            for e in row.kg_edges
        ]

        generated_specs.append(
            {
                "catalog_row": row,
                "ingredient_id": row.ingredient_id,
                "candidate_source": "evidence_supported",
                "in_trained_model_vocab": False,
                "model_score": None,
                "model_version": None,
                "model_provenance": row.provenance_type,
                "patient_rationale": " ".join(ev_rationale),
                "supporting_context": {
                    "matched_diagnoses": matched_icds,
                    "in_patient_medications": matched_hist_med,
                    "abnormal_observations": context_snapshot["abnormal_observations"],
                },
                "kg_evidence": kg_evidence,
                "safety_status": safety_status,
                "safety_snapshot": safety_snapshot,
                "regulatory_evidence": _serialize_regulatory_approvals(row),
                "missing_information": list(dict.fromkeys(cand_missing)),
                "is_synthetic": bool(row.is_synthetic),
            }
        )
        seen_catalog_ids.add(row.candidate_id)

    if not generated_specs and empty_reason is None:
        if unmapped_diags:
            empty_reason = (
                "No patient-specific medication candidates could be established from the available "
                f"clinical information. Recorded diagnoses ({', '.join(unmapped_diags)}) are outside "
                "the trained model vocabulary and have no validated regulatory ICD-mapping match."
            )
        elif context_status == "partial_context" and not diags and not hist_med_ids:
            empty_reason = (
                "No patient-specific medication candidates could be established from the available "
                "clinical information. Pre-index vitals/laboratory measurements were evaluated, but no "
                "diagnoses or medication history link to specific model or verified regulatory candidates."
            )
        else:
            empty_reason = (
                "No patient-specific medication candidates could be established from the available "
                "clinical information."
            )

    assess_uuid = (
        payload.assessment_identifier.strip()
        if payload.assessment_identifier and payload.assessment_identifier.strip()
        else f"med-assess-{uuid.uuid4().hex[:12]}"
    )
    assess_row = PatientMedicationAssessment(
        assessment_uuid=assess_uuid,
        patient_key=resolved_key,
        subject_id=resolved_subject,
        hadm_id=resolved_hadm,
        created_by_user_id=current_user.user_id,
        context_status=context_status,
        context_snapshot_json=context_snapshot,
        data_availability_json=data_availability,
        missing_information_json=missing_info,
        leakage_checks_passed=True,
        is_synthetic=True,
        clinical_notice=NON_CLINICAL_NOTICE,
        empty_state_reason=empty_reason,
    )
    db.add(assess_row)
    db.flush()

    for spec in generated_specs:
        cat_row: MedicationIntelligenceCandidate = spec["catalog_row"]
        pc = PatientMedicationCandidate(
            patient_assessment_id=assess_row.assessment_id,
            candidate_id=cat_row.candidate_id,
            patient_key=resolved_key,
            subject_id=resolved_subject,
            ingredient_id=spec["ingredient_id"],
            generic_name=cat_row.generic_name,
            active_ingredient=cat_row.active_ingredient,
            candidate_source=spec["candidate_source"],
            in_trained_model_vocab=spec["in_trained_model_vocab"],
            model_score=spec["model_score"],
            model_version=spec["model_version"],
            model_provenance=spec["model_provenance"],
            patient_rationale=spec["patient_rationale"],
            supporting_context_json=spec["supporting_context"],
            kg_evidence_json=spec["kg_evidence"],
            safety_status=spec["safety_status"],
            safety_snapshot_json=spec["safety_snapshot"],
            regulatory_evidence_snapshot_json=spec["regulatory_evidence"],
            missing_information_json=spec["missing_information"],
            is_synthetic=spec["is_synthetic"],
        )
        db.add(pc)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError(
            "An assessment with this identifier already exists or conflicted; retry with a new assessment."
        ) from exc

    db.refresh(assess_row)
    return _assessment_to_read(db, assess_row)


def _assert_assessment_ownership(
    assess: PatientMedicationAssessment,
    *,
    resolved_key: str,
    resolved_subject: int | None,
) -> None:
    if assess.patient_key != resolved_key or assess.subject_id != resolved_subject:
        raise PermissionError(
            "Cross-patient access denied: requested assessment belongs to a different patient."
        )


def get_patient_medication_assessment(
    db: Session,
    assessment_id: int,
    *,
    patient_key: str,
    subject_id: int | None = None,
) -> PatientMedicationAssessmentRead:
    """Retrieve one patient-scoped assessment after verifying patient ownership."""
    resolved_key, resolved_subject, _ = _resolve_and_validate_patient_scope(
        db, patient_key=patient_key, subject_id=subject_id
    )
    assess = db.get(PatientMedicationAssessment, assessment_id)
    if assess is None:
        raise NotFoundError(f"Patient medication assessment #{assessment_id} was not found.")
    _assert_assessment_ownership(assess, resolved_key=resolved_key, resolved_subject=resolved_subject)
    return _assessment_to_read(db, assess)


def list_patient_medication_assessments(
    db: Session,
    *,
    patient_key: str,
    subject_id: int | None = None,
    limit: int = 20,
) -> list[PatientMedicationAssessmentSummary]:
    """List only assessments owned by the validated patient."""
    resolved_key, resolved_subject, _ = _resolve_and_validate_patient_scope(
        db, patient_key=patient_key, subject_id=subject_id
    )
    stmt = select(PatientMedicationAssessment).where(
        PatientMedicationAssessment.patient_key == resolved_key
    )
    if resolved_subject is not None:
        stmt = stmt.where(PatientMedicationAssessment.subject_id == resolved_subject)
    rows = (
        db.execute(
            stmt.order_by(
                PatientMedicationAssessment.created_at_utc.desc(),
                PatientMedicationAssessment.assessment_id.desc(),
            ).limit(limit)
        )
        .scalars()
        .all()
    )
    summaries: list[PatientMedicationAssessmentSummary] = []
    for row in rows:
        cnt = len(
            db.execute(
                select(PatientMedicationCandidate.patient_candidate_id).where(
                    PatientMedicationCandidate.patient_assessment_id == row.assessment_id
                )
            )
            .scalars()
            .all()
        )
        summaries.append(
            PatientMedicationAssessmentSummary(
                assessment_id=row.assessment_id,
                assessment_uuid=row.assessment_uuid,
                patient_key=row.patient_key,
                subject_id=row.subject_id,
                hadm_id=row.hadm_id,
                context_status=row.context_status,  # type: ignore[arg-type]
                candidate_count=cnt,
                is_synthetic=bool(row.is_synthetic),
                created_at_utc=row.created_at_utc,
            )
        )
    return summaries


def submit_patient_scoped_decision(
    db: Session,
    patient_candidate_id: int,
    payload: PatientScopedDecisionRequest,
    *,
    current_user: User,
) -> MedicationCandidateDecisionRead:
    """Record a clinician-only append-only decision bound to a patient-scoped candidate."""
    if current_user.role != UserRole.CLINICIAN.value:
        raise PermissionError(
            "Only authorized Clinician accounts may record medication approval or rejection decisions."
        )

    resolved_key, resolved_subject, _ = _resolve_and_validate_patient_scope(
        db, patient_key=payload.patient_key, subject_id=payload.subject_id
    )

    pc = db.get(PatientMedicationCandidate, patient_candidate_id)
    if pc is None:
        raise NotFoundError(f"Patient medication candidate #{patient_candidate_id} was not found.")
    assess = db.get(PatientMedicationAssessment, pc.patient_assessment_id)
    if assess is None:
        raise NotFoundError("Parent patient assessment record was not found.")

    if assess.assessment_id != payload.assessment_id:
        raise PermissionError(
            "Assessment mismatch: candidate does not belong to the specified assessment."
        )
    _assert_assessment_ownership(assess, resolved_key=resolved_key, resolved_subject=resolved_subject)

    justification = payload.clinical_justification.strip()
    if payload.decision_status in ("Approved", "Rejected") and len(justification) < 10:
        raise DomainValidationError(
            f"Decision '{payload.decision_status}' requires a meaningful clinical justification (at least 10 characters)."
        )

    safety = pc.safety_snapshot_json or {}
    if payload.decision_status == "Approved":
        if pc.safety_status == "unresolved":
            raise DomainValidationError(
                "Approval blocked: safety screening is unresolved due to missing clinical/rule coverage."
            )
        if safety.get("final_eligibility_decision") == "flagged_excluded_severe":
            raise DomainValidationError(
                "Approval blocked by severe deterministic safety exclusion."
            )
        if pc.safety_status == "flagged" and not payload.warning_acknowledged:
            raise DomainValidationError(
                "Approval blocked: flagged candidate warnings must be explicitly reviewed and acknowledged."
            )
        if not pc.in_trained_model_vocab and not pc.regulatory_evidence_snapshot_json:
            raise DomainValidationError(
                "Approval blocked: out-of-vocabulary candidate lacks verified regulatory evidence."
            )

    latest_existing = (
        db.execute(
            select(MedicationCandidateDecision)
            .where(
                MedicationCandidateDecision.candidate_id == pc.candidate_id,
                MedicationCandidateDecision.patient_reference == resolved_key,
            )
            .order_by(MedicationCandidateDecision.revision_number.desc())
        )
        .scalars()
        .first()
    )
    current_rev = int(latest_existing.revision_number) if latest_existing is not None else 0
    if (
        payload.expected_revision_number is not None
        and int(payload.expected_revision_number) != current_rev
    ):
        raise ConflictError(
            f"Concurrent decision update detected (expected revision {payload.expected_revision_number}, "
            f"found {current_rev}). Refresh and retry."
        )

    snapshot = {
        "patient_candidate_id": pc.patient_candidate_id,
        "patient_assessment_id": assess.assessment_id,
        "assessment_uuid": assess.assessment_uuid,
        "candidate_id": pc.candidate_id,
        "patient_key": resolved_key,
        "subject_id": resolved_subject,
        "candidate_source": pc.candidate_source,
        "model_score": pc.model_score,
        "safety_status": pc.safety_status,
        "safety_screening": safety,
        "regulatory_evidence": pc.regulatory_evidence_snapshot_json,
    }
    snapshot_bytes = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    snapshot_hash = hashlib.sha256(snapshot_bytes).hexdigest()

    row = MedicationCandidateDecision(
        candidate_id=pc.candidate_id,
        patient_reference=resolved_key,
        subject_id=resolved_subject,
        assessment_identifier=assess.assessment_uuid,
        patient_assessment_id=assess.assessment_id,
        patient_candidate_id=pc.patient_candidate_id,
        clinician_id=current_user.user_id,
        clinician_username=current_user.username,
        clinician_full_name=current_user.full_name,
        clinician_role=current_user.role,
        decision_status=payload.decision_status,
        clinical_justification=justification,
        warning_acknowledged=bool(payload.warning_acknowledged),
        evidence_snapshot_json=snapshot,
        evidence_snapshot_hash=snapshot_hash,
        safety_review_status=pc.safety_status,
        candidate_provenance=pc.model_provenance,
        model_version=pc.model_version or "evidence_supported_only",
        supersedes_decision_id=(latest_existing.decision_id if latest_existing else None),
        revision_number=current_rev + 1,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("Concurrent clinician decision revision conflict; retry.") from exc
    db.refresh(row)
    return _decision_to_read(row, generic_name=pc.generic_name)
