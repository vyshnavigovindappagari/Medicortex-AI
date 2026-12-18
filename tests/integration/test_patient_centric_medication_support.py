"""PostgreSQL integration tests for Patient-Centric Medication Support & Isolation."""

from __future__ import annotations

from collections.abc import Generator
from datetime import date, datetime, timezone

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from backend.app.core.database import engine, get_db
from backend.app.core.rate_limit import rate_limiter
from backend.app.core.security import create_access_token, hash_password
from backend.app.main import app
from backend.app.models.ehr import Admission, ClinicalMeasurement, Diagnosis, Medication, Patient
from backend.app.models.safety import DrugIngredient
from backend.app.models.medication_intelligence import (
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationRegulatoryApproval,
)
from backend.app.models.user import User, UserRole


@pytest.fixture()
def pt_med_db() -> Generator[Session, None, None]:
    """Isolated PostgreSQL savepoint transaction preserving existing application & Phase 17 rows."""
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


def _make_user(session: Session, username: str, role: UserRole) -> tuple[User, dict[str, str]]:
    u = User(
        username=username,
        email=f"{username}@medicortex.test",
        full_name=f"Dr. {username}",
        hashed_password=hash_password("PatientMedPass!123"),
        role=role.value,
        is_active=True,
    )
    session.add(u)
    session.commit()
    session.refresh(u)
    tok = create_access_token(subject=u.user_id, role=u.role)
    return u, {"Authorization": f"Bearer {tok}"}


def test_patient_centric_end_to_end_isolation_and_pg_append_only_trigger(pt_med_db: Session) -> None:
    """Verify full patient scoping, cross-patient 403, out-of-vocab null scores, and DB trigger."""
    _, clin_headers = _make_user(pt_med_db, "pcm_clinician", UserRole.CLINICIAN)
    _, admin_headers = _make_user(pt_med_db, "pcm_admin", UserRole.ADMIN)
    _, res_headers = _make_user(pt_med_db, "pcm_researcher", UserRole.RESEARCHER)

    pt_a = Patient(gender="F", dob=date(1965, 3, 12), split_group="test")
    pt_b = Patient(gender="M", dob=date(1958, 9, 24), split_group="test")
    pt_med_db.add_all([pt_a, pt_b])
    pt_med_db.flush()

    adm_a = Admission(
        subject_id=pt_a.subject_id,
        admittime=datetime(2026, 1, 10, 8, 0, tzinfo=timezone.utc),
        mortality_index_time=datetime(2026, 1, 11, 8, 0, tzinfo=timezone.utc),
    )
    adm_b = Admission(
        subject_id=pt_b.subject_id,
        admittime=datetime(2026, 2, 10, 8, 0, tzinfo=timezone.utc),
        mortality_index_time=datetime(2026, 2, 11, 8, 0, tzinfo=timezone.utc),
    )
    pt_med_db.add_all([adm_a, adm_b])
    pt_med_db.flush()

    if pt_med_db.get(DrugIngredient, 6) is None:
        pt_med_db.add(DrugIngredient(ingredient_id=6, name="synth_metformin"))
        pt_med_db.flush()

    pt_med_db.add_all(
        [
            Diagnosis(
                hadm_id=adm_a.hadm_id,
                icd9_code="4019",
                recorded_time=datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc),
                is_billing_code=False,
            ),
            Diagnosis(
                hadm_id=adm_b.hadm_id,
                icd9_code="25000",
                recorded_time=datetime(2026, 2, 10, 10, 0, tzinfo=timezone.utc),
                is_billing_code=False,
            ),
            ClinicalMeasurement(
                hadm_id=adm_b.hadm_id,
                itemid=50912,
                category="creatinine",
                charttime=datetime(2026, 2, 10, 14, 0, tzinfo=timezone.utc),
                valuenum=2.1,
                standardized_value=2.1,
                unit="mg/dL",
            ),
            Medication(
                hadm_id=adm_b.hadm_id,
                drug_raw="synth_metformin",
                ingredient_id=6,
                starttime=datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc),
            ),
        ]
    )

    src = (
        pt_med_db.query(MedicationEvidenceSource)
        .filter(MedicationEvidenceSource.source_key == "fda_drugsfda")
        .one_or_none()
    )
    if src is None:
        src = MedicationEvidenceSource(
            source_key="fda_drugsfda",
            source_name="U.S. FDA Drugs@FDA (Official Approvals Database)",
            jurisdiction="FDA",
            official_url="https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda",
            sync_status="synced",
            records_synced_count=2,
        )
        pt_med_db.add(src)
        pt_med_db.flush()

    ev_match_b = MedicationIntelligenceCandidate(
        canonical_key="ing:glp1evidencedrug",
        generic_name="GLP1-EVIDENCE-DRUG",
        brand_names_json=["GlpBrand"],
        active_ingredient="glp1evidencedrug",
        drug_class="GLP-1",
        dosage_forms_json=["INJECTION"],
        routes_json=["SUBCUTANEOUS"],
        approved_indications_json=["Type 2 diabetes mellitus glycemic management."],
        approved_icd_prefixes_json=["250"],
        candidate_category="newly_approved_evidence_supported",
        in_trained_model_vocab=False,
        model_ranking_status="unavailable_out_of_vocab",
        provenance_type="verified_regulatory_evidence",
        is_synthetic=False,
        evidence_completeness_status="complete",
    )
    ev_global_unrelated = MedicationIntelligenceCandidate(
        canonical_key="ing:globalcatalogonly",
        generic_name="GLOBAL-CATALOG-UNRELATED",
        brand_names_json=[],
        active_ingredient="globalcatalogonly",
        drug_class="Unrelated",
        dosage_forms_json=["TABLET"],
        routes_json=["ORAL"],
        approved_indications_json=["Unrelated rare disorder."],
        approved_icd_prefixes_json=["799"],
        candidate_category="newly_approved_evidence_supported",
        in_trained_model_vocab=False,
        model_ranking_status="unavailable_out_of_vocab",
        provenance_type="verified_regulatory_evidence",
        is_synthetic=False,
        evidence_completeness_status="complete",
    )
    pt_med_db.add_all([ev_match_b, ev_global_unrelated])
    pt_med_db.flush()
    for c, app_no in [(ev_match_b, "NDA299100"), (ev_global_unrelated, "NDA299200")]:
        pt_med_db.add(
            MedicationRegulatoryApproval(
                candidate_id=c.candidate_id,
                source_id=src.source_id,
                jurisdiction="FDA",
                approval_status="newly_approved",
                verification_status="verified_official",
                application_or_doc_ref=app_no,
                official_source_url=f"https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo={app_no[3:]}",
                document_reference=f"Drugs@FDA {app_no}",
                evidence_excerpt="Verified official FDA approval.",
                retrieved_at_utc=datetime.now(timezone.utc),
            )
        )
    pt_med_db.commit()

    client = TestClient(app)

    # 1. Hydrate strictly patient-scoped clinical context
    ctx_a = client.get(f"/api/v1/patients/{pt_a.subject_id}/clinical-context", headers=clin_headers)
    ctx_b = client.get(f"/api/v1/patients/{pt_b.subject_id}/clinical-context", headers=clin_headers)
    assert ctx_a.status_code == 200 and ctx_b.status_code == 200
    assert [d["icd_code"] for d in ctx_a.json()["pre_index_diagnoses"]] == ["4019"]
    assert ctx_a.json()["known_allergy_classes"] is None
    assert [d["icd_code"] for d in ctx_b.json()["pre_index_diagnoses"]] == ["25000"]
    assert ctx_b.json()["vitals_and_labs"]["creatinine"] == 2.1

    # 2. Generate Patient A & Patient B assessments
    resp_a = client.post(
        "/api/v1/patient-medication-support/assessments",
        json={
            "subject_id": pt_a.subject_id,
            "patient_key": f"patient-{pt_a.subject_id}",
            "patient": {
                "age_at_admission": 61.0,
                "gender": "F",
                "pre_index_diagnoses": [{"icd_code": "4019"}],
                "vitals_and_labs": {"creatinine": 1.0, "inr": 1.0},
                "known_allergy_classes": [],
                "active_ingredient_ids": [4],
            },
        },
        headers=clin_headers,
    )
    assert resp_a.status_code == 201, resp_a.text
    data_a = resp_a.json()
    cand_names_a = {c["generic_name"] for c in data_a["candidates"]}
    assert "GLP1-EVIDENCE-DRUG" not in cand_names_a
    assert "GLOBAL-CATALOG-UNRELATED" not in cand_names_a

    resp_b = client.post(
        "/api/v1/patient-medication-support/assessments",
        json={
            "subject_id": pt_b.subject_id,
            "patient_key": f"patient-{pt_b.subject_id}",
            "patient": {
                "age_at_admission": 68.0,
                "gender": "M",
                "pre_index_diagnoses": [{"icd_code": "25000"}],
                "vitals_and_labs": {"creatinine": 2.1, "inr": 1.0},
                "known_allergy_classes": [],
                "active_ingredient_ids": [6],
            },
        },
        headers=clin_headers,
    )
    assert resp_b.status_code == 201, resp_b.text
    data_b = resp_b.json()
    cand_names_b = {c["generic_name"] for c in data_b["candidates"]}
    assert "GLP1-EVIDENCE-DRUG" in cand_names_b
    assert "GLOBAL-CATALOG-UNRELATED" not in cand_names_b
    ev_b = next(c for c in data_b["candidates"] if c["generic_name"] == "GLP1-EVIDENCE-DRUG")
    assert ev_b["model_score"] is None
    assert ev_b["candidate_source"] == "evidence_supported"

    # 3. Cross-patient isolation (403 Forbidden)
    cross_get = client.get(
        f"/api/v1/patient-medication-support/assessments/{data_a['assessment_id']}",
        params={"patient_key": f"patient-{pt_b.subject_id}", "subject_id": pt_b.subject_id},
        headers=clin_headers,
    )
    assert cross_get.status_code == 403

    # 4. Clinician-only RBAC + append-only PostgreSQL trigger verification
    eligible_a = next(c for c in data_a["candidates"] if c["safety_status"] == "eligible")
    dec_payload = {
        "assessment_id": data_a["assessment_id"],
        "patient_key": f"patient-{pt_a.subject_id}",
        "subject_id": pt_a.subject_id,
        "decision_status": "Approved",
        "clinical_justification": "Patient BP and renal labs reviewed; safe for consideration.",
    }
    assert (
        client.post(
            f"/api/v1/patient-medication-support/candidates/{eligible_a['patient_candidate_id']}/decision",
            json=dec_payload,
            headers=admin_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/api/v1/patient-medication-support/candidates/{eligible_a['patient_candidate_id']}/decision",
            json=dec_payload,
            headers=res_headers,
        ).status_code
        == 403
    )

    ok_dec = client.post(
        f"/api/v1/patient-medication-support/candidates/{eligible_a['patient_candidate_id']}/decision",
        json=dec_payload,
        headers=clin_headers,
    )
    assert ok_dec.status_code == 201
    dec_id = ok_dec.json()["decision_id"]

    # Direct SQL UPDATE / DELETE MUST be rejected by PostgreSQL append-only trigger!
    for sql in [
        f"UPDATE ehr.medication_candidate_decisions SET decision_status = 'Rejected' WHERE decision_id = {dec_id}",
        f"DELETE FROM ehr.medication_candidate_decisions WHERE decision_id = {dec_id}",
    ]:
        sp = pt_med_db.begin_nested()
        with pytest.raises(DBAPIError, match="append-only"):
            pt_med_db.execute(text(sql))
        sp.rollback()
