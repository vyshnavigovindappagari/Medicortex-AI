"""Unit tests for Phase 17 Regulatory Intelligence, KG Extension & Clinician Approval Policy."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.database import Base
from backend.app.core.security import hash_password
from backend.app.models.medication_intelligence import (
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationRegulatoryApproval,
)
from backend.app.models.safety import ContraindicationRule, DdiRule, DrugIngredient
from backend.app.models.user import User, UserRole
from backend.app.schemas.clinical_support import PatientClinicalInput
from backend.app.schemas.medication_intelligence import MedicationDecisionCreate
from backend.app.services.exceptions import ConflictError, DomainValidationError
from backend.app.services.medication_intelligence_service import (
    ensure_default_sources,
    list_unified_candidates,
    sync_regulatory_sources,
)
from backend.app.services.medication_review_decision_service import (
    list_medication_decision_history,
    submit_clinician_medication_decision,
)
from ml.medication_intelligence import (
    CdscoApprovalAdapter,
    FdaDrugsAtFdaAdapter,
    KgEdgeSpec,
    assert_out_of_vocab_not_scored,
    build_kg_edges_for_candidate,
    validate_kg_edge_spec,
)


def _sqlite_session() -> Session:
    engine = create_engine(
        "sqlite:///:memory:",
        execution_options={"schema_translate_map": {"safety": None, "ehr": None, "public": None}},
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _mock_fda_transport(*, fail_http: bool = False) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        if fail_http:
            return httpx.Response(503, json={"error": "Service unavailable"})
        url_str = str(request.url)
        if "drugsfda.json" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "application_number": "NDA219001",
                            "openfda": {
                                "generic_name": ["NOVELINIB"],
                                "brand_name": ["NOVELIX"],
                                "substance_name": ["NOVELINIB HCL"],
                                "pharm_class_epc": ["Kinase Inhibitor [EPC]"],
                                "rxcui": ["9990011"],
                            },
                            "products": [{"dosage_form": "TABLET", "route": "ORAL"}],
                            "submissions": [
                                {
                                    "submission_type": "ORIG",
                                    "submission_status": "AP",
                                    "submission_status_date": "20260615",
                                }
                            ],
                        },
                        {
                            # Duplicate active ingredient to verify deduplication
                            "application_number": "NDA219002",
                            "openfda": {
                                "generic_name": ["NOVELINIB"],
                                "brand_name": ["NOVELIX XR"],
                                "substance_name": ["NOVELINIB"],
                                "rxcui": ["9990011"],
                            },
                            "products": [{"dosage_form": "TABLET, EXTENDED RELEASE", "route": "ORAL"}],
                            "submissions": [
                                {
                                    "submission_type": "ORIG",
                                    "submission_status": "AP",
                                    "submission_status_date": "20260701",
                                }
                            ],
                        },
                    ]
                },
            )
        if "label.json" in url_str:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "indications_and_usage": ["Indicated for adult targeted oncology management."],
                            "contraindications": ["Severe hepatic impairment."],
                            "drug_interactions": ["Strong CYP3A4 inhibitors may raise exposure."],
                        }
                    ]
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


def test_fda_cdsco_adapters_dedup_and_unavailable_handling(tmp_path: Path) -> None:
    """Verify FDA/CDSCO normalization, deduplication, invalid JSON, and unavailable states."""
    fda = FdaDrugsAtFdaAdapter(transport=_mock_fda_transport(fail_http=False))
    res = fda.fetch_recent_approvals(limit=5, reference_today=date(2026, 12, 14))
    assert res.sync_status == "synced"
    # Both NDA records share normalized active ingredient -> deduplicated into 1 record with 2 brand/approval entries
    assert len(res.records) == 1
    rec = res.records[0]
    assert len(rec.approvals) == 2
    assert rec.approvals[0].jurisdiction == "FDA"
    assert rec.approvals[0].approval_status == "newly_approved"
    assert "accessdata.fda.gov" in rec.approvals[0].official_source_url

    # Unavailable FDA returns clean unavailable state without fabricating records
    fda_down = FdaDrugsAtFdaAdapter(transport=_mock_fda_transport(fail_http=True))
    res_down = fda_down.fetch_recent_approvals(limit=5)
    assert res_down.sync_status == "unavailable"
    assert res_down.records == []
    assert "503" in (res_down.error_message or "")

    # CDSCO snapshot import vs malformed file vs unavailable portal
    cdsco_json = tmp_path / "cdsco_verified.json"
    cdsco_json.write_text(
        json.dumps(
            {
                "approvals": [
                    {
                        "active_ingredient": "NOVELINIB",
                        "generic_name": "Novelinib",
                        "brand_names": ["Novelinib-IN"],
                        "drug_class": "Kinase Inhibitor",
                        "approval_date": "2026-08-20",
                        "document_reference": "CDSCO-ND-2026-088",
                        "official_source_url": "https://cdsco.gov.in/example-approval",
                        "approved_indications": ["Adult targeted therapy per CDSCO form CT-21."],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    cdsco_ok = CdscoApprovalAdapter(verified_export_path=cdsco_json)
    cdsco_res = cdsco_ok.fetch_recent_approvals(reference_today=date(2026, 12, 14))
    assert cdsco_res.sync_status == "synced"
    assert len(cdsco_res.records) == 1
    assert cdsco_res.records[0].approvals[0].jurisdiction == "CDSCO"

    bad_json = tmp_path / "bad_cdsco.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    cdsco_bad = CdscoApprovalAdapter(verified_export_path=bad_json)
    assert cdsco_bad.fetch_recent_approvals().sync_status == "unavailable"

    cdsco_portal = CdscoApprovalAdapter(
        transport=httpx.MockTransport(lambda req: httpx.Response(502))
    )
    portal_res = cdsco_portal.fetch_recent_approvals()
    assert portal_res.sync_status == "unavailable"
    assert portal_res.records == []


def test_kg_schema_validation_and_out_of_vocab_scoring_guard() -> None:
    """Verify KG schema invariants, deduplication, provenance flags, and out-of-vocab BPR guard."""
    with pytest.raises(ValueError):
        validate_kg_edge_spec(
            KgEdgeSpec(
                relation_type="invalid_rel",
                target_node_type="x",
                target_node_key="k",
                target_node_label="L",
                provenance_source="src",
                evidence_url=None,
                is_synthetic=False,
                is_verified=True,
            )
        )
    with pytest.raises(ValueError):
        validate_kg_edge_spec(
            KgEdgeSpec(
                relation_type="medication_drug_class",
                target_node_type="drug_class",
                target_node_key="class:test",
                target_node_label="Test",
                provenance_source="synth",
                evidence_url=None,
                is_synthetic=True,
                is_verified=True,
            )
        )

    # Out-of-vocab medicine cannot have a GraphSAGE score
    with pytest.raises(ValueError):
        assert_out_of_vocab_not_scored(
            ingredient_id=999,
            trained_medication_vocab={1: 0, 2: 1},
            model_score=0.75,
        )

    fda = FdaDrugsAtFdaAdapter(transport=_mock_fda_transport())
    rec = fda.fetch_recent_approvals(limit=2).records[0]
    edges = build_kg_edges_for_candidate(rec, is_synthetic=False)
    rel_types = {e.relation_type for e in edges}
    assert "medication_active_ingredient" in rel_types
    assert "medication_approved_indication" in rel_types
    assert "medication_regulatory_approval" in rel_types
    assert "medication_evidence_source" in rel_types
    assert all(e.is_verified and not e.is_synthetic for e in edges)


def test_clinician_decision_policies_rbac_and_immutable_history(tmp_path: Path) -> None:
    """Verify approval policies (unresolved/flagged/insufficient/justification), RBAC & history."""
    db = _sqlite_session()
    try:
        clinician = User(
            username="clin1",
            email="clin1@test.local",
            full_name="Dr. Clin",
            hashed_password=hash_password("Pass123!"),
            role=UserRole.CLINICIAN.value,
            is_active=True,
        )
        admin = User(
            username="adm1",
            email="adm1@test.local",
            full_name="Sys Admin",
            hashed_password=hash_password("Pass123!"),
            role=UserRole.ADMIN.value,
            is_active=True,
        )
        researcher = User(
            username="res1",
            email="res1@test.local",
            full_name="Ada Res",
            hashed_password=hash_password("Pass123!"),
            role=UserRole.RESEARCHER.value,
            is_active=True,
        )
        db.add_all([clinician, admin, researcher])
        db.commit()

        # Sync FDA candidate (Type B out-of-vocab, no ingredient_id -> unresolved safety)
        sync_res = sync_regulatory_sources(
            db,
            fda_adapter=FdaDrugsAtFdaAdapter(transport=_mock_fda_transport()),
            cdsco_adapter=CdscoApprovalAdapter(
                transport=httpx.MockTransport(lambda req: httpx.Response(503))
            ),
        )
        assert sync_res.imported_candidates_count == 1
        assert len(sync_res.unavailable_sources) == 1

        unified = list_unified_candidates(db, patient_reference="pat-77")
        type_b = [
            c for c in unified.candidates if c.candidate_category == "newly_approved_evidence_supported"
        ]
        assert len(type_b) == 1
        new_cand = type_b[0]
        assert new_cand.model_score is None
        assert new_cand.model_ranking_status == "unavailable_out_of_vocab"
        assert new_cand.safety_screening.overall_category == "unresolved"

        # 1. Admin & Researcher blocked by clinician-only guard
        for non_clin in (admin, researcher):
            with pytest.raises(PermissionError):
                submit_clinician_medication_decision(
                    db,
                    new_cand.candidate_id,
                    MedicationDecisionCreate(
                        patient_reference="pat-77",
                        decision_status="More Information Required",
                        clinical_justification="Need review.",
                    ),
                    current_user=non_clin,
                )

        # 2. Approval blocked because safety screening is unresolved
        with pytest.raises(DomainValidationError, match="unresolved"):
            submit_clinician_medication_decision(
                db,
                new_cand.candidate_id,
                MedicationDecisionCreate(
                    patient_reference="pat-77",
                    decision_status="Approved",
                    clinical_justification="Attempting approval despite unresolved screening.",
                ),
                current_user=clinician,
            )

        # 3. Missing justification rejected for Reject
        with pytest.raises(DomainValidationError, match="justification"):
            submit_clinician_medication_decision(
                db,
                new_cand.candidate_id,
                MedicationDecisionCreate(
                    patient_reference="pat-77",
                    decision_status="Rejected",
                    clinical_justification="short",
                ),
                current_user=clinician,
            )

        # 4. Request More Information succeeds (Revision #1)
        rev1 = submit_clinician_medication_decision(
            db,
            new_cand.candidate_id,
            MedicationDecisionCreate(
                patient_reference="pat-77",
                decision_status="More Information Required",
                clinical_justification="Missing normalized DDI rule linkage for novel oncology agent.",
            ),
            current_user=clinician,
        )
        assert rev1.revision_number == 1

        # 5. Concurrent revision conflict raises ConflictError
        with pytest.raises(ConflictError):
            submit_clinician_medication_decision(
                db,
                new_cand.candidate_id,
                MedicationDecisionCreate(
                    patient_reference="pat-77",
                    decision_status="Rejected",
                    clinical_justification="Stale revision check.",
                    expected_revision_number=0,
                ),
                current_user=clinician,
            )

        # 6. Reconsideration appends Revision #2 & preserves Revision #1 in immutable history
        rev2 = submit_clinician_medication_decision(
            db,
            new_cand.candidate_id,
            MedicationDecisionCreate(
                patient_reference="pat-77",
                decision_status="Rejected",
                clinical_justification="Rejected due to unresolved DDI coverage for this patient.",
                expected_revision_number=1,
            ),
            current_user=clinician,
        )
        assert rev2.revision_number == 2
        assert rev2.supersedes_decision_id == rev1.decision_id

        hist = list_medication_decision_history(db, patient_reference="pat-77")
        assert hist.total == 2
        assert [item.revision_number for item in hist.items] == [2, 1]

        # 7. Insufficient-evidence candidate blocks Approved even if ingredient linked
        insuff = MedicationIntelligenceCandidate(
            canonical_key="ing:unverifiedtest",
            generic_name="UnverifiedTest",
            brand_names_json=[],
            active_ingredient="UnverifiedTest",
            dosage_forms_json=[],
            routes_json=[],
            approved_indications_json=[],
            approved_icd_prefixes_json=[],
            candidate_category="insufficient_evidence",
            in_trained_model_vocab=False,
            model_ranking_status="unavailable_out_of_vocab",
            provenance_type="unverified",
            is_synthetic=False,
            evidence_completeness_status="insufficient",
        )
        db.add(insuff)
        db.commit()
        with pytest.raises(DomainValidationError, match="insufficient|lacks verified"):
            submit_clinician_medication_decision(
                db,
                insuff.candidate_id,
                MedicationDecisionCreate(
                    patient_reference="pat-77",
                    decision_status="Approved",
                    clinical_justification="Cannot approve insufficient evidence.",
                ),
                current_user=clinician,
            )

        # 8. Flagged caution candidate (synth_lisinopril/spironolactone DDI = moderate) requires warning_acknowledged
        ing_a = DrugIngredient(ingredient_id=4, name="synth_lisinopril")
        ing_b = DrugIngredient(ingredient_id=5, name="synth_spironolactone")
        db.add_all([ing_a, ing_b])
        db.flush()
        db.add(
            DdiRule(
                ingredient_a_id=4,
                ingredient_b_id=5,
                severity="moderate",
                description="Moderate hyperkalemia caution.",
                source_version="TEST_V1",
            )
        )
        db.commit()

        synth_lis = db.execute(
            db.query(MedicationIntelligenceCandidate)
            .filter(MedicationIntelligenceCandidate.generic_name == "synth_lisinopril")
            .statement
        ).scalar_one()
        pat_ctx = PatientClinicalInput(
            age_at_admission=65,
            gender="F",
            active_ingredient_ids=[5],
            known_allergy_classes=[],
            pre_index_diagnoses=[{"icd_code": "4019"}],
        )
        with pytest.raises(DomainValidationError, match="acknowledged"):
            submit_clinician_medication_decision(
                db,
                synth_lis.candidate_id,
                MedicationDecisionCreate(
                    patient_reference="pat-77",
                    decision_status="Approved",
                    clinical_justification="Moderate potassium monitor acceptable.",
                    warning_acknowledged=False,
                    patient_context=pat_ctx,
                ),
                current_user=clinician,
            )

        approved_caution = submit_clinician_medication_decision(
            db,
            synth_lis.candidate_id,
            MedicationDecisionCreate(
                patient_reference="pat-77",
                decision_status="Approved",
                clinical_justification="Moderate potassium monitor acceptable with daily BMP.",
                warning_acknowledged=True,
                patient_context=pat_ctx,
            ),
            current_user=clinician,
        )
        assert approved_caution.decision_status == "Approved"
        assert approved_caution.warning_acknowledged is True
    finally:
        db.close()
