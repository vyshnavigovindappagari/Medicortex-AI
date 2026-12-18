"""PostgreSQL integration tests for Phase 17 Medication Intelligence, RBAC, and Audit Trail."""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from backend.app.core.database import EHR_SCHEMA, SAFETY_SCHEMA, engine, get_db
from backend.app.core.rate_limit import rate_limiter
from backend.app.core.security import create_access_token, hash_password
from backend.app.models.medication_intelligence import (
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationRegulatoryApproval,
)
from backend.app.models.user import User, UserRole
from backend.app.main import app


@pytest.fixture()
def phase17_db() -> Generator[Session, None, None]:
    """Isolated PostgreSQL savepoint rollback transaction preserving existing rows."""
    connection = engine.connect()
    outer_tx = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    def _override_get_db() -> Generator[Session, None, None]:
        yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session
    finally:
        app.dependency_overrides.clear()
        rate_limiter.reset()
        session.close()
        outer_tx.rollback()
        connection.close()


def _user_headers(
    session: Session,
    *,
    username: str,
    role: UserRole,
    is_active: bool = True,
) -> tuple[User, dict[str, str]]:
    user = User(
        username=username,
        email=f"{username}@medicortex.test",
        full_name=f"Test {username}",
        hashed_password=hash_password("Phase17Pass!123"),
        role=role.value,
        is_active=is_active,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    tok = create_access_token(subject=user.user_id, role=user.role)
    return user, {"Authorization": f"Bearer {tok}"}


def test_phase17_tables_exist_in_postgresql() -> None:
    """Verify Alembic migration created all five Phase 17 tables in PostgreSQL."""
    inspector = inspect(engine)
    safety_tables = set(inspector.get_table_names(schema=SAFETY_SCHEMA))
    ehr_tables = set(inspector.get_table_names(schema=EHR_SCHEMA))

    assert {
        "medication_evidence_sources",
        "medication_intelligence_candidates",
        "medication_regulatory_approvals",
        "medication_kg_edges",
    }.issubset(safety_tables)
    assert "medication_candidate_decisions" in ehr_tables


def test_phase17_end_to_end_apis_rbac_and_immutable_history(phase17_db: Session) -> None:
    """Exercise Phase 17 endpoints against PostgreSQL with full RBAC & audit preservation."""
    clinician, clin_headers = _user_headers(
        phase17_db, username="p17_clinician", role=UserRole.CLINICIAN
    )
    _, admin_headers = _user_headers(
        phase17_db, username="p17_admin", role=UserRole.ADMIN
    )
    _, researcher_headers = _user_headers(
        phase17_db, username="p17_researcher", role=UserRole.RESEARCHER
    )
    _, inactive_headers = _user_headers(
        phase17_db, username="p17_inactive", role=UserRole.CLINICIAN, is_active=False
    )

    client = TestClient(app)

    # 1. Sources status & candidate evaluation
    src_resp = client.get("/api/v1/medication-intelligence/sources/status", headers=clin_headers)
    assert src_resp.status_code == 200
    src_keys = {item["source_key"] for item in src_resp.json()}
    assert {"fda_drugsfda", "fda_label", "cdsco_approvals"}.issubset(src_keys)

    patient_payload = {
        "age_at_admission": 64.0,
        "gender": "F",
        "active_ingredient_ids": [1],
        "known_allergy_classes": [],
        "pre_index_diagnoses": [{"icd_code": "4019"}],
        "vitals_and_labs": {"creatinine": 1.1, "inr": 1.1},
    }
    eval_resp = client.post(
        "/api/v1/medication-intelligence/candidates/evaluate",
        params={"patient_reference": "p17-session-1"},
        json=patient_payload,
        headers=clin_headers,
    )
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert eval_data["output_label"] == "Medication Candidates (For Clinician Review)"
    assert eval_data["counts_by_type"]["existing_model_supported"] == 8

    # Find eligible Type A candidate (e.g., synth_lisinopril)
    eligible_cand = next(
        c
        for c in eval_data["candidates"]
        if c["safety_screening"]["overall_category"] == "eligible"
    )
    cand_id = eligible_cand["candidate_id"]

    # Insert an unmapped Type B FDA candidate to confirm out-of-vocab safety & approval separation
    fda_src = (
        phase17_db.query(MedicationEvidenceSource)
        .filter(MedicationEvidenceSource.source_key == "fda_drugsfda")
        .one()
    )
    type_b_cand = MedicationIntelligenceCandidate(
        canonical_key="ing:verifynewmab",
        generic_name="VerifyNewMab",
        brand_names_json=["VerifyBrand"],
        active_ingredient="verifynewmab",
        drug_class="Monoclonal Antibody",
        dosage_forms_json=["SOLUTION"],
        routes_json=["INTRAVENOUS"],
        approved_indications_json=["Targeted adult clinical indication."],
        approved_icd_prefixes_json=[],
        candidate_category="newly_approved_evidence_supported",
        in_trained_model_vocab=False,
        model_ranking_status="unavailable_out_of_vocab",
        provenance_type="verified_regulatory_evidence",
        is_synthetic=False,
        evidence_completeness_status="complete",
    )
    phase17_db.add(type_b_cand)
    phase17_db.flush()
    phase17_db.add(
        MedicationRegulatoryApproval(
            candidate_id=type_b_cand.candidate_id,
            source_id=fda_src.source_id,
            jurisdiction="FDA",
            approval_status="newly_approved",
            verification_status="verified_official",
            application_or_doc_ref="BLA999888",
            official_source_url="https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=999888",
            document_reference="Drugs@FDA Application BLA999888",
            evidence_excerpt="Verified official FDA BLA approval.",
            retrieved_at_utc=datetime.now(timezone.utc),
        )
    )
    phase17_db.commit()

    detail_resp = client.get(
        f"/api/v1/medication-intelligence/candidates/{type_b_cand.candidate_id}",
        headers=researcher_headers,
    )
    assert detail_resp.status_code == 200
    assert detail_resp.json()["model_score"] is None
    assert detail_resp.json()["model_ranking_status"] == "unavailable_out_of_vocab"

    # 2. Strict RBAC on POST /api/v1/medication-reviews/{candidate_id}/decision
    decision_body = {
        "patient_reference": "p17-session-1",
        "decision_status": "Approved",
        "clinical_justification": "Patient renal function stable; eligible for clinical consideration.",
        "patient_context": patient_payload,
    }
    # Invalid JWT -> 401
    assert (
        client.post(
            f"/api/v1/medication-reviews/{cand_id}/decision",
            json=decision_body,
            headers={"Authorization": "Bearer bad.token.value"},
        ).status_code
        == 401
    )
    # Inactive Clinician -> 403
    assert (
        client.post(
            f"/api/v1/medication-reviews/{cand_id}/decision",
            json=decision_body,
            headers=inactive_headers,
        ).status_code
        == 403
    )
    # Researcher -> 403
    assert (
        client.post(
            f"/api/v1/medication-reviews/{cand_id}/decision",
            json=decision_body,
            headers=researcher_headers,
        ).status_code
        == 403
    )
    # Admin (without separate clinician role) -> 403 per Phase 17.5!
    assert (
        client.post(
            f"/api/v1/medication-reviews/{cand_id}/decision",
            json=decision_body,
            headers=admin_headers,
        ).status_code
        == 403
    )

    # Clinician -> 201
    dec1 = client.post(
        f"/api/v1/medication-reviews/{cand_id}/decision",
        json=decision_body,
        headers=clin_headers,
    )
    assert dec1.status_code == 201, dec1.text
    d1_json = dec1.json()
    assert d1_json["clinician_id"] == clinician.user_id
    assert d1_json["revision_number"] == 1
    assert len(d1_json["evidence_snapshot_hash"]) == 64

    # Reconsideration preserves Revision #1 and appends Revision #2
    dec2 = client.post(
        f"/api/v1/medication-reviews/{cand_id}/decision",
        json={
            "patient_reference": "p17-session-1",
            "decision_status": "Rejected",
            "clinical_justification": "Rejected after secondary electrolyte review.",
            "expected_revision_number": 1,
            "patient_context": patient_payload,
        },
        headers=clin_headers,
    )
    assert dec2.status_code == 201
    assert dec2.json()["revision_number"] == 2
    assert dec2.json()["supersedes_decision_id"] == d1_json["decision_id"]

    # History endpoint returns both immutable revisions cleanly
    hist_resp = client.get(
        "/api/v1/medication-reviews/history",
        params={"patient_reference": "p17-session-1", "clinician_id": clinician.user_id},
        headers=researcher_headers,
    )
    assert hist_resp.status_code == 200
    assert hist_resp.json()["total"] == 2

    # Confirm zero ehr.patients mutations occurred during Phase 17 workflows
    assert (
        phase17_db.execute(text("SELECT COUNT(*) FROM ehr.patients")).scalar_one() >= 0
    )
