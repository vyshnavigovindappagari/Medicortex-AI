"""Service layer for Phase 17 Verified Medication Intelligence & Knowledge Graph Extension."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml.branch_b_medication.config import CANDIDATE_OUTPUT_LABEL
from ml.branch_b_medication.graphsage_bpr import (
    extract_candidate_graph_drivers,
    predict_for_unseen_patient,
)
from ml.branch_b_medication.safety_screener import PatientClinicalState
from ml.medication_intelligence import (
    CDSCO_OFFICIAL_URL,
    FDA_DRUGSFDA_ABOUT_URL,
    FDA_DRUGSFDA_DOCS_URL,
    FDA_LABEL_DOCS_URL,
    CdscoApprovalAdapter,
    FdaDrugsAtFdaAdapter,
    NormalizedMedicineEvidence,
    assert_out_of_vocab_not_scored,
    build_canonical_key,
    build_kg_edges_for_candidate,
    validate_official_source_url,
)

from ..core.config import PROJECT_ROOT, settings
from ..models.medication_intelligence import (
    MedicationCandidateDecision,
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationKgEdge,
    MedicationRegulatoryApproval,
)
from ..models.safety import DrugIngredient
from ..schemas.clinical_support import PatientClinicalInput
from ..schemas.medication_intelligence import (
    MedicationCandidateDecisionRead,
    MedicationKgEdgeRead,
    MedicationRegulatoryApprovalRead,
    MedicationSourceSyncResponse,
    MedicationSourceSyncStatusRead,
    SafetyEvaluationSnapshot,
    UnifiedMedicationCandidateRead,
    UnifiedMedicationCandidatesResponse,
)
from .clinical_ml_service import NON_CLINICAL_NOTICE, _build_safety_state, _resolve_safety_screener
from .exceptions import NotFoundError
from .model_registry import ModelRegistry

_DEFAULT_SOURCES: tuple[dict[str, str], ...] = (
    {
        "source_key": "fda_drugsfda",
        "source_name": "U.S. FDA Drugs@FDA (Official Approvals Database)",
        "jurisdiction": "FDA",
        "official_url": FDA_DRUGSFDA_ABOUT_URL,
        "license_or_access_note": (
            "Public official U.S. FDA Drugs@FDA resource queried via openFDA (optional FDA_API_KEY)."
        ),
    },
    {
        "source_key": "fda_label",
        "source_name": "U.S. FDA Structured Prescribing Labels (Label Evidence Only)",
        "jurisdiction": "FDA",
        "official_url": FDA_LABEL_DOCS_URL,
        "license_or_access_note": (
            "FDA SPL prescribing label sections (indications, contraindications, interactions); "
            "label evidence alone does not establish FDA approval."
        ),
    },
    {
        "source_key": "cdsco_approvals",
        "source_name": "CDSCO Official Approved New Drugs Registry",
        "jurisdiction": "CDSCO",
        "official_url": CDSCO_OFFICIAL_URL,
        "license_or_access_note": (
            "Official CDSCO Approved New Drugs listing; supports verified JSON snapshot via CDSCO_VERIFIED_PATH without scraping."
        ),
    },
)

NON_PRESCRIBING_MED_DECISION_NOTICE = (
    "Clinician approval marks a candidate for further clinical consideration only. "
    "It is never an automatic prescription, medication order, or dosage authorization."
)


def ensure_default_sources(db: Session) -> dict[str, MedicationEvidenceSource]:
    """Ensure registered regulatory source metadata rows exist cleanly in PostgreSQL."""
    existing = {
        row.source_key: row
        for row in db.execute(select(MedicationEvidenceSource)).scalars().all()
    }
    changed = False
    for meta in _DEFAULT_SOURCES:
        existing_row = existing.get(meta["source_key"])
        if existing_row is None:
            row = MedicationEvidenceSource(
                source_key=meta["source_key"],
                source_name=meta["source_name"],
                jurisdiction=meta["jurisdiction"],
                official_url=meta["official_url"],
                license_or_access_note=meta["license_or_access_note"],
                sync_status="never_synced",
                records_synced_count=0,
            )
            db.add(row)
            existing[meta["source_key"]] = row
            changed = True
        else:
            if existing_row.official_url != meta["official_url"]:
                existing_row.official_url = meta["official_url"]
                changed = True
            if existing_row.source_name != meta["source_name"]:
                existing_row.source_name = meta["source_name"]
                changed = True
            if existing_row.license_or_access_note != meta["license_or_access_note"]:
                existing_row.license_or_access_note = meta["license_or_access_note"]
                changed = True
    if changed:
        db.commit()
        for row in existing.values():
            db.refresh(row)
    return existing


def _load_branch_b_vocab_catalog() -> list[dict[str, Any]]:
    vocab_path = (
        Path(settings.ML_ARTIFACTS_DIR) / "branch_b" / "medication_vocabulary.json"
    )
    if not vocab_path.is_absolute():
        vocab_path = (PROJECT_ROOT / vocab_path).resolve()
    if not vocab_path.is_file():
        return []
    payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    return list(payload.get("ingredients") or [])


def ensure_existing_graph_candidates(db: Session) -> list[MedicationIntelligenceCandidate]:
    """Sync the 8 frozen Branch B vocabulary ingredients as Type A intelligence candidates."""
    catalog = _load_branch_b_vocab_catalog()
    existing_by_key = {
        row.canonical_key: row
        for row in db.execute(select(MedicationIntelligenceCandidate)).scalars().all()
    }
    db_ing_ids = {
        int(i)
        for i in db.execute(select(DrugIngredient.ingredient_id)).scalars().all()
    }

    changed = False
    for item in catalog:
        ing_id = int(item["ingredient_id"])
        ing_name = str(item["ingredient_name"])
        canonical_key = build_canonical_key(
            active_ingredient=ing_name,
            generic_name=ing_name,
            rxnorm_cui=item.get("rxnorm_cui"),
        )
        # Only set FK ingredient_id if present in safety.drug_ingredients to preserve FK integrity
        linked_ing_id = ing_id if ing_id in db_ing_ids else None
        cand = existing_by_key.get(canonical_key)
        if cand is None:
            cand = MedicationIntelligenceCandidate(
                canonical_key=canonical_key,
                ingredient_id=linked_ing_id,
                generic_name=ing_name,
                brand_names_json=[],
                active_ingredient=ing_name,
                drug_class="Synthetic Branch B Knowledge Graph Vocabulary",
                dosage_forms_json=[],
                routes_json=[],
                approved_indications_json=[],
                approved_icd_prefixes_json=[],
                contraindications_summary=(
                    "Evaluated dynamically via SafetyScreener against configured reference rules."
                ),
                interactions_summary=(
                    "Evaluated dynamically via SafetyScreener against configured DDI rules."
                ),
                candidate_category="existing_model_supported",
                in_trained_model_vocab=True,
                model_ranking_status="supported",
                provenance_type="synthetic_model_vocab",
                is_synthetic=True,
                evidence_completeness_status="partial",
            )
            db.add(cand)
            db.flush()
            existing_by_key[canonical_key] = cand
            changed = True

            # Add provenance-tagged synthetic active ingredient KG edge (deduped)
            edge = MedicationKgEdge(
                candidate_id=cand.candidate_id,
                relation_type="medication_active_ingredient",
                target_node_type="active_ingredient",
                target_node_key=f"synth_vocab:{ing_id}",
                target_node_label=f"{ing_name} (Branch B vocab ID {ing_id})",
                provenance_source="branch_b_synthetic_vocabulary",
                evidence_url=None,
                is_synthetic=True,
                is_verified=False,
                metadata_json={"branch_b_ingredient_id": ing_id},
            )
            db.add(edge)
    if changed:
        db.commit()

    return list(existing_by_key.values())


def _serialize_source_status(row: MedicationEvidenceSource) -> MedicationSourceSyncStatusRead:
    docs_url: str | None = None
    if row.source_key == "fda_drugsfda":
        docs_url = validate_official_source_url(FDA_DRUGSFDA_DOCS_URL)
    return MedicationSourceSyncStatusRead(
        source_id=row.source_id,
        source_key=row.source_key,
        source_name=row.source_name,
        jurisdiction=row.jurisdiction,
        official_url=validate_official_source_url(row.official_url),
        documentation_url=docs_url,
        license_or_access_note=row.license_or_access_note,
        sync_status=row.sync_status,
        last_attempt_at_utc=row.last_attempt_at_utc,
        last_successful_sync_at_utc=row.last_successful_sync_at_utc,
        last_error=row.last_error,
        records_synced_count=int(row.records_synced_count or 0),
    )


def get_sources_status(db: Session) -> list[MedicationSourceSyncStatusRead]:
    """Return regulatory source sync states without invoking external network calls."""
    sources = ensure_default_sources(db)
    return [
        _serialize_source_status(sources[key])
        for key in ("fda_drugsfda", "fda_label", "cdsco_approvals")
        if key in sources
    ]


def _upsert_normalized_candidate(
    db: Session,
    rec: NormalizedMedicineEvidence,
    *,
    source_map: dict[str, MedicationEvidenceSource],
) -> tuple[MedicationIntelligenceCandidate, bool]:
    """Upsert normalized regulatory medicine without silently entering GraphSAGE vocabulary."""
    existing = db.execute(
        select(MedicationIntelligenceCandidate).where(
            MedicationIntelligenceCandidate.canonical_key == rec.canonical_key
        )
    ).scalar_one_or_none()

    has_verified_approval = any(
        a.verification_status == "verified_official" for a in rec.approvals
    )
    has_indications = len(rec.approved_indications) > 0
    if has_verified_approval and has_indications:
        completeness = "complete"
        category = "newly_approved_evidence_supported"
    elif has_verified_approval:
        completeness = "partial"
        category = "newly_approved_evidence_supported"
    else:
        completeness = "insufficient"
        category = "insufficient_evidence"

    created = existing is None
    if existing is None:
        existing = MedicationIntelligenceCandidate(
            canonical_key=rec.canonical_key,
            ingredient_id=None,
            generic_name=rec.generic_name,
            brand_names_json=rec.brand_names,
            active_ingredient=rec.active_ingredient,
            drug_class=rec.drug_class,
            dosage_forms_json=rec.dosage_forms,
            routes_json=rec.routes,
            approved_indications_json=rec.approved_indications,
            approved_icd_prefixes_json=rec.approved_icd_prefixes,
            contraindications_summary=rec.contraindications_summary,
            interactions_summary=rec.interactions_summary,
            candidate_category=category,
            in_trained_model_vocab=False,
            model_ranking_status="unavailable_out_of_vocab",
            provenance_type="verified_regulatory_evidence",
            is_synthetic=False,
            evidence_completeness_status=completeness,
        )
        db.add(existing)
        db.flush()
    else:
        existing.brand_names_json = sorted(
            set(existing.brand_names_json or []) | set(rec.brand_names)
        )
        existing.dosage_forms_json = sorted(
            set(existing.dosage_forms_json or []) | set(rec.dosage_forms)
        )
        existing.routes_json = sorted(set(existing.routes_json or []) | set(rec.routes))
        existing.approved_indications_json = list(
            dict.fromkeys([*(existing.approved_indications_json or []), *rec.approved_indications])
        )
        existing.approved_icd_prefixes_json = list(
            dict.fromkeys([*(existing.approved_icd_prefixes_json or []), *rec.approved_icd_prefixes])
        )
        if not existing.drug_class and rec.drug_class:
            existing.drug_class = rec.drug_class
        if rec.contraindications_summary:
            existing.contraindications_summary = rec.contraindications_summary
        if rec.interactions_summary:
            existing.interactions_summary = rec.interactions_summary
        if not existing.in_trained_model_vocab:
            existing.candidate_category = category
            existing.evidence_completeness_status = completeness

    # Upsert jurisdiction-specific approvals safely
    existing_approvals = {
        (a.jurisdiction, a.application_or_doc_ref): a
        for a in db.execute(
            select(MedicationRegulatoryApproval).where(
                MedicationRegulatoryApproval.candidate_id == existing.candidate_id
            )
        )
        .scalars()
        .all()
    }
    for app in rec.approvals:
        src = source_map.get(app.source_key) or next(iter(source_map.values()))
        safe_app_url = validate_official_source_url(app.official_source_url) or ""
        sig = (app.jurisdiction, app.application_or_doc_ref)
        if sig not in existing_approvals:
            db.add(
                MedicationRegulatoryApproval(
                    candidate_id=existing.candidate_id,
                    source_id=src.source_id,
                    jurisdiction=app.jurisdiction,
                    approval_status=app.approval_status,
                    verification_status=app.verification_status,
                    approval_date=app.approval_date,
                    application_or_doc_ref=app.application_or_doc_ref,
                    official_source_url=safe_app_url,
                    document_reference=app.document_reference,
                    evidence_excerpt=app.evidence_excerpt,
                    retrieved_at_utc=app.retrieved_at_utc,
                )
            )
        else:
            row = existing_approvals[sig]
            row.approval_status = app.approval_status
            row.verification_status = app.verification_status
            row.approval_date = app.approval_date
            row.official_source_url = safe_app_url
            row.evidence_excerpt = app.evidence_excerpt
            row.retrieved_at_utc = app.retrieved_at_utc

    # Upsert validated KG edges safely without duplicates
    existing_edges = {
        (e.relation_type, e.target_node_key, e.provenance_source)
        for e in db.execute(
            select(MedicationKgEdge).where(MedicationKgEdge.candidate_id == existing.candidate_id)
        )
        .scalars()
        .all()
    }
    for spec in build_kg_edges_for_candidate(rec, is_synthetic=False):
        edge_sig = (spec.relation_type, spec.target_node_key, spec.provenance_source)
        if edge_sig not in existing_edges:
            db.add(
                MedicationKgEdge(
                    candidate_id=existing.candidate_id,
                    relation_type=spec.relation_type,
                    target_node_type=spec.target_node_type,
                    target_node_key=spec.target_node_key,
                    target_node_label=spec.target_node_label,
                    provenance_source=spec.provenance_source,
                    evidence_url=spec.evidence_url,
                    is_synthetic=spec.is_synthetic,
                    is_verified=spec.is_verified,
                    metadata_json=spec.metadata_json,
                )
            )
            existing_edges.add(edge_sig)

    return existing, created


def sync_regulatory_sources(
    db: Session,
    *,
    include_fda: bool = True,
    include_cdsco: bool = True,
    fda_limit: int = 8,
    fda_adapter: FdaDrugsAtFdaAdapter | None = None,
    cdsco_adapter: CdscoApprovalAdapter | None = None,
) -> MedicationSourceSyncResponse:
    """Synchronize FDA Drugs@FDA & CDSCO adapters cleanly without fabricating on failure."""
    source_map = ensure_default_sources(db)
    ensure_existing_graph_candidates(db)

    now_utc = datetime.now(timezone.utc)
    imported_count = 0
    updated_count = 0
    unavailable: list[str] = []

    if include_fda:
        adapter = fda_adapter or FdaDrugsAtFdaAdapter(
            api_key=settings.FDA_API_KEY,
            timeout_seconds=settings.REGULATORY_HTTP_TIMEOUT_SECONDS,
        )
        res = adapter.fetch_recent_approvals(limit=fda_limit)
        src_row = source_map["fda_drugsfda"]
        label_row = source_map["fda_label"]
        src_row.last_attempt_at_utc = res.attempted_at_utc
        label_row.last_attempt_at_utc = res.attempted_at_utc
        src_row.sync_status = res.sync_status
        src_row.last_error = res.error_message
        if res.sync_status == "synced":
            src_row.last_successful_sync_at_utc = res.successful_sync_at_utc
            src_row.records_synced_count = len(res.records)
            label_row.sync_status = "synced"
            label_row.last_successful_sync_at_utc = res.successful_sync_at_utc
            label_row.records_synced_count = sum(
                1 for r in res.records if r.approved_indications
            )
            label_row.last_error = None
            for rec in res.records:
                _, created = _upsert_normalized_candidate(db, rec, source_map=source_map)
                if created:
                    imported_count += 1
                else:
                    updated_count += 1
        else:
            label_row.sync_status = "unavailable"
            label_row.last_error = res.error_message
            unavailable.append(f"FDA Drugs@FDA: {res.error_message or 'unavailable'}")

    if include_cdsco:
        cdsco_path: Path | None = None
        if settings.CDSCO_VERIFIED_PATH.strip():
            raw_p = Path(settings.CDSCO_VERIFIED_PATH.strip())
            cdsco_path = raw_p if raw_p.is_absolute() else (PROJECT_ROOT / raw_p).resolve()

        adapter_cdsco = cdsco_adapter or CdscoApprovalAdapter(
            verified_export_path=cdsco_path,
            timeout_seconds=settings.REGULATORY_HTTP_TIMEOUT_SECONDS,
        )
        res_cdsco = adapter_cdsco.fetch_recent_approvals()
        cdsco_row = source_map["cdsco_approvals"]
        cdsco_row.last_attempt_at_utc = res_cdsco.attempted_at_utc
        cdsco_row.sync_status = res_cdsco.sync_status
        cdsco_row.last_error = res_cdsco.error_message
        if res_cdsco.sync_status == "synced":
            cdsco_row.last_successful_sync_at_utc = res_cdsco.successful_sync_at_utc
            cdsco_row.records_synced_count = len(res_cdsco.records)
            for rec in res_cdsco.records:
                _, created = _upsert_normalized_candidate(db, rec, source_map=source_map)
                if created:
                    imported_count += 1
                else:
                    updated_count += 1
        else:
            unavailable.append(f"CDSCO: {res_cdsco.error_message or 'unavailable'}")

    db.commit()
    statuses = get_sources_status(db)
    notice = (
        "Regulatory synchronization completed with external availability warnings; missing sources "
        "were never fabricated."
        if unavailable
        else "Regulatory synchronization completed successfully."
    )
    return MedicationSourceSyncResponse(
        synced_at_utc=now_utc,
        sources=statuses,
        imported_candidates_count=imported_count,
        updated_candidates_count=updated_count,
        unavailable_sources=unavailable,
        notice=notice,
    )


def _decision_to_read(
    row: MedicationCandidateDecision,
    *,
    generic_name: str,
) -> MedicationCandidateDecisionRead:
    return MedicationCandidateDecisionRead(
        decision_id=row.decision_id,
        candidate_id=row.candidate_id,
        candidate_generic_name=generic_name,
        patient_reference=row.patient_reference,
        subject_id=row.subject_id,
        assessment_identifier=row.assessment_identifier,
        clinician_id=row.clinician_id,
        clinician_username=row.clinician_username,
        clinician_full_name=row.clinician_full_name,
        clinician_role=row.clinician_role,
        decision_status=row.decision_status,  # type: ignore[arg-type]
        clinical_justification=row.clinical_justification,
        warning_acknowledged=bool(row.warning_acknowledged),
        evidence_snapshot_json=dict(row.evidence_snapshot_json or {}),
        evidence_snapshot_hash=row.evidence_snapshot_hash,
        safety_review_status=row.safety_review_status,
        candidate_provenance=row.candidate_provenance,
        model_version=row.model_version,
        supersedes_decision_id=row.supersedes_decision_id,
        revision_number=int(row.revision_number),
        non_prescribing_notice=NON_PRESCRIBING_MED_DECISION_NOTICE,
        created_at_utc=row.created_at_utc,
        updated_at_utc=row.updated_at_utc,
    )


def _build_candidate_view(
    db: Session,
    cand: MedicationIntelligenceCandidate,
    *,
    registry: ModelRegistry | None,
    patient_context: PatientClinicalInput | None,
    patient_reference: str,
    bpr_scores_by_ing: dict[int, float],
    graph_drivers_ctx: dict[str, Any] | None,
    screener: Any,
    safety_state: PatientClinicalState,
) -> UnifiedMedicationCandidateRead:
    vocab_ing_id: int | None = None
    for edge in cand.kg_edges:
        if (
            edge.relation_type == "medication_active_ingredient"
            and isinstance(edge.metadata_json, dict)
            and edge.metadata_json.get("branch_b_ingredient_id") is not None
        ):
            vocab_ing_id = int(edge.metadata_json["branch_b_ingredient_id"])
            break

    eff_ing_id = cand.ingredient_id if cand.ingredient_id is not None else vocab_ing_id
    model_score: float | None = None
    model_ver: str | None = None
    graph_evidence: list[dict[str, Any]] = []

    if cand.in_trained_model_vocab and eff_ing_id is not None and eff_ing_id in bpr_scores_by_ing:
        model_score = float(bpr_scores_by_ing[eff_ing_id])
        model_ver = "7.1.0"
        if registry is not None and graph_drivers_ctx is not None:
            b_bundle = registry.get_branch_b()
            payload = b_bundle.payload
            drivers = extract_candidate_graph_drivers(
                diagnoses_icd=graph_drivers_ctx["diags"],
                historical_ingredient_ids=graph_drivers_ctx["hist"],
                diagnosis_vocab=payload["diagnosis_vocab"],
                medication_vocab=payload["medication_vocab"],
                medication_catalog=payload["medication_catalog"],
                diag_med_edge_index=payload["diag_med_edge_index"],
                target_ingredient_id=eff_ing_id,
            )
            for link in drivers.get("matched_diag_med_links", []):
                graph_evidence.append(
                    {
                        "relation": "diagnosis_associated_with_medication",
                        "source": f"diagnosis:{link['icd_code']}",
                        "target": cand.generic_name,
                        "is_synthetic": True,
                    }
                )
    else:
        # Strict Phase 17.3 guard: out-of-vocab medicines NEVER receive fabricated BPR scores
        trained_vocab = (
            registry.get_branch_b().payload["medication_vocab"]
            if registry is not None
            else {}
        )
        assert_out_of_vocab_not_scored(
            ingredient_id=eff_ing_id if cand.in_trained_model_vocab else None,
            trained_medication_vocab=trained_vocab,
            model_score=model_score,
        )

    verdict = screener.screen_candidate(
        candidate_ingredient_id=eff_ing_id,
        candidate_ingredient_name=cand.generic_name,
        candidate_rank=1,
        model_score=model_score if model_score is not None else 0.0,
        patient_state=safety_state,
    )
    if verdict["is_eligible"]:
        safety_cat = "eligible"
    elif verdict["final_eligibility_decision"] in ("flagged_excluded_severe", "flagged_caution"):
        safety_cat = "flagged"
    else:
        safety_cat = "unresolved"

    approvals: list[MedicationRegulatoryApprovalRead] = []
    for a in cand.regulatory_approvals:
        safe_url = validate_official_source_url(a.official_source_url)
        if safe_url is None:
            scope = "unavailable"
        elif safe_url.rstrip("/") in {
            FDA_DRUGSFDA_ABOUT_URL.rstrip("/"),
            FDA_DRUGSFDA_DOCS_URL.rstrip("/"),
            FDA_LABEL_DOCS_URL.rstrip("/"),
            CDSCO_OFFICIAL_URL.rstrip("/"),
        }:
            scope = "general_listing"
        else:
            scope = "record_specific"
        source_display = (
            a.source.source_name
            if a.source and a.source.source_name
            else ("U.S. FDA Drugs@FDA" if a.jurisdiction == "FDA" else "CDSCO Approved New Drugs Registry")
        )
        approvals.append(
            MedicationRegulatoryApprovalRead(
                approval_id=a.approval_id,
                jurisdiction=a.jurisdiction,  # type: ignore[arg-type]
                approval_status=a.approval_status,  # type: ignore[arg-type]
                verification_status=a.verification_status,
                approval_date=a.approval_date,
                application_or_doc_ref=a.application_or_doc_ref,
                official_source_url=safe_url,
                link_scope=scope,  # type: ignore[arg-type]
                source_display_name=source_display,
                document_reference=a.document_reference,
                evidence_excerpt=a.evidence_excerpt,
                retrieved_at_utc=a.retrieved_at_utc,
                source_key=a.source.source_key if a.source else "unknown",
            )
        )

    missing_warnings = list(verdict.get("missing_clinical_information", []))
    if not cand.in_trained_model_vocab:
        missing_warnings.append(
            "Out-of-vocabulary medicine: excluded from frozen GraphSAGE+BPR model scoring."
        )
    if not approvals and not cand.is_synthetic:
        missing_warnings.append("No verified FDA or CDSCO approval record attached.")
    if cand.evidence_completeness_status == "insufficient":
        missing_warnings.append("Insufficient clinical/regulatory evidence for clinician approval.")

    if cand.candidate_category == "existing_model_supported":
        rationale = (
            f"Included from trained Branch B synthetic GraphSAGE+BPR vocabulary "
            f"(score={model_score:.3f}). Model score reflects synthetic graph association only, not safety."
            if model_score is not None
            else "Included from trained Branch B synthetic GraphSAGE+BPR vocabulary."
        )
    elif cand.candidate_category == "newly_approved_evidence_supported":
        jurisdictions = ", ".join(sorted({a.jurisdiction for a in approvals})) or "Official Registry"
        rationale = (
            f"Included from verified regulatory approval intelligence ({jurisdictions}); "
            "evaluated independently of frozen GraphSAGE+BPR ranking."
        )
    else:
        rationale = (
            "Flagged as insufficient evidence; missing verified regulatory indication or safety linkage."
        )

    latest_decision_row = (
        db.execute(
            select(MedicationCandidateDecision)
            .where(
                MedicationCandidateDecision.candidate_id == cand.candidate_id,
                MedicationCandidateDecision.patient_reference == patient_reference,
            )
            .order_by(MedicationCandidateDecision.revision_number.desc())
        )
        .scalars()
        .first()
    )

    return UnifiedMedicationCandidateRead(
        candidate_id=cand.candidate_id,
        canonical_key=cand.canonical_key,
        ingredient_id=eff_ing_id,
        generic_name=cand.generic_name,
        brand_names=list(cand.brand_names_json or []),
        active_ingredient=cand.active_ingredient,
        drug_class=cand.drug_class,
        dosage_forms=list(cand.dosage_forms_json or []),
        routes=list(cand.routes_json or []),
        approved_indications=list(cand.approved_indications_json or []),
        approved_icd_prefixes=list(cand.approved_icd_prefixes_json or []),
        contraindications_summary=cand.contraindications_summary,
        interactions_summary=cand.interactions_summary,
        candidate_category=cand.candidate_category,  # type: ignore[arg-type]
        in_trained_model_vocab=bool(cand.in_trained_model_vocab),
        model_ranking_status=cand.model_ranking_status,  # type: ignore[arg-type]
        model_score=model_score,
        model_version=model_ver,
        provenance_type=cand.provenance_type,
        is_synthetic=bool(cand.is_synthetic),
        evidence_completeness_status=cand.evidence_completeness_status,
        inclusion_rationale=rationale,
        graph_relationship_evidence=graph_evidence,
        regulatory_approvals=approvals,
        kg_edges=[
            MedicationKgEdgeRead(
                edge_id=e.edge_id,
                relation_type=e.relation_type,
                target_node_type=e.target_node_type,
                target_node_key=e.target_node_key,
                target_node_label=e.target_node_label,
                provenance_source=e.provenance_source,
                evidence_url=validate_official_source_url(e.evidence_url),
                is_synthetic=bool(e.is_synthetic),
                is_verified=bool(e.is_verified),
                metadata_json=dict(e.metadata_json or {}),
            )
            for e in cand.kg_edges
        ],
        safety_screening=SafetyEvaluationSnapshot(
            overall_category=safety_cat,  # type: ignore[arg-type]
            final_eligibility_decision=verdict["final_eligibility_decision"],
            ddi_status=verdict["ddi_status"],
            contraindication_status=verdict["contraindication_status"],
            allergy_status=verdict.get("allergy_status", "not_found"),
            severity=verdict.get("severity"),
            explanation=list(verdict.get("explanation", [])),
            missing_clinical_information=list(verdict.get("missing_clinical_information", [])),
            rule_source=verdict["rule_source"],
            is_synthetic_rules=bool(verdict["is_synthetic_rules"]),
        ),
        missing_data_warnings=list(dict.fromkeys(missing_warnings)),
        current_decision=(
            _decision_to_read(latest_decision_row, generic_name=cand.generic_name)
            if latest_decision_row is not None
            else None
        ),
    )


def _compute_bpr_context(
    registry: ModelRegistry | None,
    patient_context: PatientClinicalInput | None,
) -> tuple[dict[int, float], dict[str, Any] | None]:
    if registry is None:
        return {}, None
    try:
        b_bundle = registry.get_branch_b()
    except Exception:
        return {}, None

    payload = b_bundle.payload
    diags = (
        [d.icd_code.strip() for d in patient_context.pre_index_diagnoses if not d.is_billing_code]
        if patient_context is not None
        else []
    )
    hist_ings = (
        sorted(
            {
                int(m.ingredient_id)
                for m in patient_context.historical_medications
                if m.ingredient_id is not None
            }
            | set(patient_context.active_ingredient_ids or [])
        )
        if patient_context is not None
        else []
    )
    ranked = predict_for_unseen_patient(
        b_bundle.model,
        diagnoses_icd=diags,
        historical_ingredient_ids=hist_ings,
        diagnosis_vocab=payload["diagnosis_vocab"],
        medication_vocab=payload["medication_vocab"],
        medication_catalog=payload["medication_catalog"],
        diag_med_edge_index=payload["diag_med_edge_index"],
        patient_age=patient_context.age_at_admission if patient_context else 60.0,
        gender=patient_context.gender if patient_context else None,
        is_age_89_plus=patient_context.is_age_89_plus if patient_context else False,
    )
    scores_map = {int(item["ingredient_id"]): float(item["bpr_score"]) for item in ranked}
    return scores_map, {"diags": diags, "hist": hist_ings}


def list_unified_candidates(
    db: Session,
    *,
    registry: ModelRegistry | None = None,
    patient_context: PatientClinicalInput | None = None,
    patient_reference: str = "session-patient-1",
    candidate_category: str | None = None,
    jurisdiction: str | None = None,
    safety_category: str | None = None,
) -> UnifiedMedicationCandidatesResponse:
    """List Type A, B, and C candidates with independent safety screening & provenance."""
    ensure_default_sources(db)
    all_rows = ensure_existing_graph_candidates(db)

    screener, _ = _resolve_safety_screener(db, "auto")
    if patient_context is not None:
        safety_state, _ = _build_safety_state(patient_context)
    else:
        safety_state = PatientClinicalState(
            active_ingredient_ids=None,
            known_allergy_classes=None,
            diagnoses_icd=[],
            labs={},
        )

    scores_map, drivers_ctx = _compute_bpr_context(registry, patient_context)
    views: list[UnifiedMedicationCandidateRead] = []
    for row in sorted(all_rows, key=lambda r: (0 if r.in_trained_model_vocab else 1, r.candidate_id)):
        view = _build_candidate_view(
            db,
            row,
            registry=registry,
            patient_context=patient_context,
            patient_reference=patient_reference,
            bpr_scores_by_ing=scores_map,
            graph_drivers_ctx=drivers_ctx,
            screener=screener,
            safety_state=safety_state,
        )
        views.append(view)

    counts_by_type = {
        "existing_model_supported": sum(
            1 for v in views if v.candidate_category == "existing_model_supported"
        ),
        "newly_approved_evidence_supported": sum(
            1 for v in views if v.candidate_category == "newly_approved_evidence_supported"
        ),
        "insufficient_evidence": sum(
            1 for v in views if v.candidate_category == "insufficient_evidence"
        ),
    }
    counts_by_safety = {
        "eligible": sum(1 for v in views if v.safety_screening.overall_category == "eligible"),
        "flagged": sum(1 for v in views if v.safety_screening.overall_category == "flagged"),
        "unresolved": sum(1 for v in views if v.safety_screening.overall_category == "unresolved"),
    }

    filtered = views
    if candidate_category:
        filtered = [v for v in filtered if v.candidate_category == candidate_category]
    if jurisdiction:
        norm_j = jurisdiction.strip().upper()
        filtered = [
            v
            for v in filtered
            if any(a.jurisdiction == norm_j for a in v.regulatory_approvals)
        ]
    if safety_category:
        filtered = [
            v for v in filtered if v.safety_screening.overall_category == safety_category
        ]

    return UnifiedMedicationCandidatesResponse(
        output_label=CANDIDATE_OUTPUT_LABEL,
        generated_at_utc=datetime.now(timezone.utc),
        patient_reference=patient_reference,
        clinical_notice=NON_CLINICAL_NOTICE,
        total_candidates=len(filtered),
        counts_by_type=counts_by_type,
        counts_by_safety=counts_by_safety,
        candidates=filtered,
    )


def get_unified_candidate_detail(
    db: Session,
    candidate_id: int,
    *,
    registry: ModelRegistry | None = None,
    patient_context: PatientClinicalInput | None = None,
    patient_reference: str = "session-patient-1",
) -> UnifiedMedicationCandidateRead:
    """Retrieve complete provenance, regulatory approvals, KG edges, safety, and review status."""
    ensure_default_sources(db)
    ensure_existing_graph_candidates(db)

    row = db.get(MedicationIntelligenceCandidate, candidate_id)
    if row is None:
        raise NotFoundError(f"Medication intelligence candidate #{candidate_id} was not found.")

    screener, _ = _resolve_safety_screener(db, "auto")
    if patient_context is not None:
        safety_state, _ = _build_safety_state(patient_context)
    else:
        safety_state = PatientClinicalState(
            active_ingredient_ids=None,
            known_allergy_classes=None,
            diagnoses_icd=[],
            labs={},
        )
    scores_map, drivers_ctx = _compute_bpr_context(registry, patient_context)
    return _build_candidate_view(
        db,
        row,
        registry=registry,
        patient_context=patient_context,
        patient_reference=patient_reference,
        bpr_scores_by_ing=scores_map,
        graph_drivers_ctx=drivers_ctx,
        screener=screener,
        safety_state=safety_state,
    )
