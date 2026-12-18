"""Unit tests for Patient-Centric, Assessment-Scoped Medication Support."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import backend.app.models  # noqa: F401
from backend.app.core.database import Base
from backend.app.models.ehr import Admission, ClinicalMeasurement, Diagnosis, Medication, Patient
from backend.app.models.medication_intelligence import (
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationRegulatoryApproval,
)
from backend.app.models.user import User, UserRole
from backend.app.schemas.clinical_support import PatientClinicalInput
from backend.app.schemas.medication_intelligence import (
    PatientMedicationSupportRequest,
    PatientScopedDecisionRequest,
)
from backend.app.services.exceptions import DomainValidationError, NotFoundError
from backend.app.services.model_registry import get_model_registry
from backend.app.services.patient_medication_service import (
    generate_patient_medication_assessment,
    get_patient_medication_assessment,
    list_patient_medication_assessments,
    submit_patient_scoped_decision,
)
from backend.app.services.patient_service import get_patient_clinical_context


def _make_sqlite_session() -> Session:
    eng = create_engine(
        "sqlite:///:memory:",
        execution_options={"schema_translate_map": {"ehr": None, "safety": None, "public": None}},
    )
    with eng.begin() as conn:
        Base.metadata.create_all(conn)
    return Session(eng)


def _seed_users_and_patients(db: Session) -> tuple[User, User, Patient, Patient]:
    clinician = User(
        username="clin_pt",
        email="clin_pt@test.local",
        full_name="Dr. Clinician",
        hashed_password="x",
        role=UserRole.CLINICIAN.value,
        is_active=True,
    )
    researcher = User(
        username="res_pt",
        email="res_pt@test.local",
        full_name="Res User",
        hashed_password="x",
        role=UserRole.RESEARCHER.value,
        is_active=True,
    )
    pt_a = Patient(gender="F", dob=date(1962, 4, 10), split_group="test")
    pt_b = Patient(gender="M", dob=date(1955, 8, 20), split_group="test")
    db.add_all([clinician, researcher, pt_a, pt_b])
    db.commit()
    for obj in (clinician, researcher, pt_a, pt_b):
        db.refresh(obj)
    return clinician, researcher, pt_a, pt_b


def test_patient_clinical_context_hydrates_only_selected_patient_pre_index() -> None:
    db = _make_sqlite_session()
    try:
        _, _, pt_a, pt_b = _seed_users_and_patients(db)
        adm_a = Admission(
            subject_id=pt_a.subject_id,
            admittime=datetime(2026, 1, 10, 8, 0, tzinfo=timezone.utc),
            mortality_index_time=datetime(2026, 1, 11, 8, 0, tzinfo=timezone.utc),
        )
        adm_b = Admission(
            subject_id=pt_b.subject_id,
            admittime=datetime(2026, 2, 1, 8, 0, tzinfo=timezone.utc),
            mortality_index_time=datetime(2026, 2, 2, 8, 0, tzinfo=timezone.utc),
        )
        db.add_all([adm_a, adm_b])
        db.flush()

        db.add_all(
            [
                Diagnosis(
                    hadm_id=adm_a.hadm_id,
                    icd9_code="4019",
                    recorded_time=datetime(2026, 1, 10, 10, 0, tzinfo=timezone.utc),
                    is_billing_code=False,
                ),
                Diagnosis(
                    hadm_id=adm_a.hadm_id,
                    icd9_code="9999",
                    recorded_time=datetime(2026, 1, 11, 9, 0, tzinfo=timezone.utc),
                    is_billing_code=True,
                ),
                Diagnosis(
                    hadm_id=adm_b.hadm_id,
                    icd9_code="25000",
                    recorded_time=datetime(2026, 2, 1, 9, 0, tzinfo=timezone.utc),
                    is_billing_code=False,
                ),
                ClinicalMeasurement(
                    hadm_id=adm_a.hadm_id,
                    itemid=50912,
                    category="creatinine",
                    charttime=datetime(2026, 1, 10, 14, 0, tzinfo=timezone.utc),
                    valuenum=1.2,
                    standardized_value=1.2,
                    unit="mg/dL",
                ),
                Medication(
                    hadm_id=adm_b.hadm_id,
                    drug_raw="synth_metformin",
                    ingredient_id=6,
                    starttime=datetime(2026, 2, 1, 11, 0, tzinfo=timezone.utc),
                ),
            ]
        )
        db.commit()

        ctx_a = get_patient_clinical_context(db, pt_a.subject_id)
        assert ctx_a.patient_key == f"patient-{pt_a.subject_id}"
        assert [d["icd_code"] for d in ctx_a.pre_index_diagnoses] == ["4019"]
        assert ctx_a.vitals_and_labs["creatinine"] == 1.2
        assert ctx_a.active_ingredient_ids is None
        assert ctx_a.known_allergy_classes is None  # Undocumented never assumed absent

        ctx_b = get_patient_clinical_context(db, pt_b.subject_id)
        assert [d["icd_code"] for d in ctx_b.pre_index_diagnoses] == ["25000"]
        assert ctx_b.active_ingredient_ids == [6]
    finally:
        db.close()


def test_patient_scoping_isolation_missing_allergies_out_of_vocab_and_no_catalog_leak() -> None:
    db = _make_sqlite_session()
    try:
        clinician, researcher, pt_a, pt_b = _seed_users_and_patients(db)
        src = MedicationEvidenceSource(
            source_key="fda_drugsfda",
            source_name="U.S. FDA Drugs@FDA (Official Approvals Database)",
            jurisdiction="FDA",
            official_url="https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda",
            sync_status="synced",
            records_synced_count=2,
        )
        db.add(src)
        db.flush()

        # Global FDA drug 1: matches ICD 25000 ONLY (e.g. Patient B, NOT Patient A)
        ev_diabetes = MedicationIntelligenceCandidate(
            canonical_key="ing:evdiabetes",
            generic_name="EVDIABETES-X",
            brand_names_json=["DiabBrand"],
            active_ingredient="evdiabetes",
            drug_class="Endocrine",
            dosage_forms_json=["TABLET"],
            routes_json=["ORAL"],
            approved_indications_json=["Glycemic control in adults with type 2 diabetes."],
            approved_icd_prefixes_json=["250"],
            candidate_category="newly_approved_evidence_supported",
            in_trained_model_vocab=False,
            model_ranking_status="unavailable_out_of_vocab",
            provenance_type="verified_regulatory_evidence",
            is_synthetic=False,
            evidence_completeness_status="complete",
        )
        # Global unrelated FDA drug 2: matches NEITHER patient -> must never leak!
        ev_unrelated = MedicationIntelligenceCandidate(
            canonical_key="ing:evunrelated",
            generic_name="UNRELATED-ONCO-Z",
            brand_names_json=[],
            active_ingredient="evunrelated",
            drug_class="Oncology",
            dosage_forms_json=["SOLUTION"],
            routes_json=["IV"],
            approved_indications_json=["Rare unrelated indication."],
            approved_icd_prefixes_json=["199"],
            candidate_category="newly_approved_evidence_supported",
            in_trained_model_vocab=False,
            model_ranking_status="unavailable_out_of_vocab",
            provenance_type="verified_regulatory_evidence",
            is_synthetic=False,
            evidence_completeness_status="complete",
        )
        db.add_all([ev_diabetes, ev_unrelated])
        db.flush()
        for c, app_no in [(ev_diabetes, "NDA290001"), (ev_unrelated, "NDA290002")]:
            db.add(
                MedicationRegulatoryApproval(
                    candidate_id=c.candidate_id,
                    source_id=src.source_id,
                    jurisdiction="FDA",
                    approval_status="newly_approved",
                    verification_status="verified_official",
                    application_or_doc_ref=app_no,
                    official_source_url=f"https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo={app_no[3:]}",
                    document_reference=f"Drugs@FDA {app_no}",
                    evidence_excerpt="Verified official record.",
                    retrieved_at_utc=datetime.now(timezone.utc),
                )
            )
        db.commit()

        registry = get_model_registry()

        # Patient A: 4019 hypertension, undocumented allergies (None!) -> unresolved safety!
        assess_a = generate_patient_medication_assessment(
            db,
            PatientMedicationSupportRequest(
                subject_id=pt_a.subject_id,
                patient_key=f"patient-{pt_a.subject_id}",
                patient=PatientClinicalInput(
                    age_at_admission=63.0,
                    gender="F",
                    pre_index_diagnoses=[{"icd_code": "4019"}],
                    vitals_and_labs={"creatinine": 1.1, "inr": 1.0, "systolic_bp": 148.0},
                    known_allergy_classes=None,
                    active_ingredient_ids=None,
                ),
            ),
            current_user=clinician,
            registry=registry,
        )
        names_a = {c.generic_name for c in assess_a.candidates}
        assert "UNRELATED-ONCO-Z" not in names_a
        assert "EVDIABETES-X" not in names_a
        assert len(assess_a.candidates) >= 1
        assert assess_a.data_availability["allergies_documented"] is False
        # Undocumented allergies must NEVER allow 'eligible' status
        assert all(c.safety_status == "unresolved" for c in assess_a.candidates)

        # Patient B: 25000 diabetes + documented NKDA ([]) + metformin -> receives EVDIABETES-X with model_score=None
        assess_b = generate_patient_medication_assessment(
            db,
            PatientMedicationSupportRequest(
                subject_id=pt_b.subject_id,
                patient_key=f"patient-{pt_b.subject_id}",
                patient=PatientClinicalInput(
                    age_at_admission=70.0,
                    gender="M",
                    pre_index_diagnoses=[{"icd_code": "25000"}],
                    vitals_and_labs={"creatinine": 1.0, "inr": 1.0},
                    known_allergy_classes=[],
                    active_ingredient_ids=[6],
                ),
            ),
            current_user=clinician,
            registry=registry,
        )
        names_b = {c.generic_name for c in assess_b.candidates}
        assert "EVDIABETES-X" in names_b
        assert "UNRELATED-ONCO-Z" not in names_b
        ev_cand_b = next(c for c in assess_b.candidates if c.generic_name == "EVDIABETES-X")
        assert ev_cand_b.candidate_source == "evidence_supported"
        assert ev_cand_b.model_score is None
        assert len(ev_cand_b.regulatory_evidence) == 1
        assert ev_cand_b.regulatory_evidence[0].application_or_doc_ref == "NDA290001"

        # Cross-patient isolation: Patient B MUST NOT retrieve Patient A's assessment
        with pytest.raises(PermissionError):
            get_patient_medication_assessment(
                db,
                assess_a.assessment_id,
                patient_key=f"patient-{pt_b.subject_id}",
                subject_id=pt_b.subject_id,
            )

        # List assessments strictly scoped per patient
        list_a = list_patient_medication_assessments(db, patient_key=f"patient-{pt_a.subject_id}", subject_id=pt_a.subject_id)
        list_b = list_patient_medication_assessments(db, patient_key=f"patient-{pt_b.subject_id}", subject_id=pt_b.subject_id)
        assert [x.assessment_id for x in list_a] == [assess_a.assessment_id]
        assert [x.assessment_id for x in list_b] == [assess_b.assessment_id]

        # Researcher CANNOT submit decision
        first_cand_b = next(c for c in assess_b.candidates if c.safety_status == "eligible")
        with pytest.raises(PermissionError):
            submit_patient_scoped_decision(
                db,
                first_cand_b.patient_candidate_id,
                PatientScopedDecisionRequest(
                    assessment_id=assess_b.assessment_id,
                    patient_key=f"patient-{pt_b.subject_id}",
                    subject_id=pt_b.subject_id,
                    decision_status="Approved",
                    clinical_justification="Attempted by non-clinician user.",
                ),
                current_user=researcher,
            )

        # Clinician CANNOT approve Patient B's candidate under Patient A's patient_key/assessment_id
        with pytest.raises(PermissionError):
            submit_patient_scoped_decision(
                db,
                first_cand_b.patient_candidate_id,
                PatientScopedDecisionRequest(
                    assessment_id=assess_a.assessment_id,
                    patient_key=f"patient-{pt_a.subject_id}",
                    subject_id=pt_a.subject_id,
                    decision_status="Approved",
                    clinical_justification="Cross-patient decision tampering check.",
                ),
                current_user=clinician,
            )

        # Clinician CAN approve eligible candidate with valid justification & matching patient/assessment
        dec = submit_patient_scoped_decision(
            db,
            first_cand_b.patient_candidate_id,
            PatientScopedDecisionRequest(
                assessment_id=assess_b.assessment_id,
                patient_key=f"patient-{pt_b.subject_id}",
                subject_id=pt_b.subject_id,
                decision_status="Approved",
                clinical_justification="Reviewed renal panel and allergy documentation; suitable for review.",
            ),
            current_user=clinician,
        )
        assert dec.revision_number == 1
        assert dec.patient_reference == f"patient-{pt_b.subject_id}"
        assert "never an automatic prescription" in dec.non_prescribing_notice.lower()

        # Missing labs-only context: evaluates labs cleanly, emits 0 fabricated candidates
        assess_labs_only = generate_patient_medication_assessment(
            db,
            PatientMedicationSupportRequest(
                subject_id=pt_a.subject_id,
                patient_key=f"patient-{pt_a.subject_id}",
                patient=PatientClinicalInput(
                    age_at_admission=55.0,
                    gender="F",
                    vitals_and_labs={"creatinine": 2.4, "systolic_bp": 86.0},
                    known_allergy_classes=None,
                ),
            ),
            current_user=clinician,
            registry=registry,
        )
        assert assess_labs_only.context_status == "partial_context"
        assert assess_labs_only.candidates == []
        assert "Elevated serum creatinine" in " ".join(assess_labs_only.context_snapshot["abnormal_observations"])
        assert "Hypotension" in " ".join(assess_labs_only.context_snapshot["abnormal_observations"])
        assert "No patient-specific medication candidates could be established" in (assess_labs_only.empty_state_reason or "")
    finally:
        db.close()
