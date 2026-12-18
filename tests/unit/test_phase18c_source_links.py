"""Unit tests for Phase 18C official FDA/CDSCO URL validation and source serialization."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import backend.app.models  # noqa: F401
from backend.app.core.database import Base
from backend.app.models.medication_intelligence import (
    MedicationEvidenceSource,
    MedicationIntelligenceCandidate,
    MedicationRegulatoryApproval,
)
from backend.app.services.medication_intelligence_service import (
    ensure_default_sources,
    get_sources_status,
    get_unified_candidate_detail,
)
from ml.medication_intelligence import (
    CDSCO_OFFICIAL_URL,
    FDA_DRUGSFDA_ABOUT_URL,
    FDA_DRUGSFDA_DOCS_URL,
    FDA_LABEL_DOCS_URL,
    CdscoApprovalAdapter,
    FdaDrugsAtFdaAdapter,
    validate_official_source_url,
)


def _sqlite_session() -> Session:
    eng = create_engine(
        "sqlite:///:memory:",
        execution_options={"schema_translate_map": {"ehr": None, "safety": None, "public": None}},
    )
    with eng.begin() as conn:
        Base.metadata.create_all(conn)
    return Session(eng)


def test_official_url_allowlist_and_injection_rejection() -> None:
    assert (
        validate_official_source_url(
            "https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda"
        )
        == FDA_DRUGSFDA_ABOUT_URL
    )
    assert validate_official_source_url("https://open.fda.gov/apis/drug/drugsfda/") == FDA_DRUGSFDA_DOCS_URL
    assert (
        validate_official_source_url(
            "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=208573"
        )
        is not None
    )
    assert (
        validate_official_source_url(
            "https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/"
        )
        == CDSCO_OFFICIAL_URL
    )
    assert (
        validate_official_source_url("https://www.cdsco.gov.in/opencms/opencms/en/Home/")
        is not None
    )

    for bad in [
        "",
        None,
        "   ",
        "javascript:alert(1)",
        "data:text/html,<svg/onload=alert(1)>",
        "http://www.fda.gov/drugs",
        "/opencms/opencms/en/Approval_new/",
        "https://api.fda.gov/drug/drugsfda.json",
        "https://evil.example.org/drugsfda",
        "https://fda.gov.evil.com/spoof",
        "https://user:pass@www.fda.gov/drugs",
        "not a url",
    ]:
        assert validate_official_source_url(bad) is None


def test_fda_and_cdsco_adapters_emit_verified_official_urls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "api.fda.gov/drug/drugsfda.json" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "application_number": "NDA208573",
                            "openfda": {
                                "generic_name": ["VENETOCLAX"],
                                "brand_name": ["VENCLEXTA"],
                                "substance_name": ["VENETOCLAX"],
                            },
                            "submissions": [
                                {
                                    "submission_type": "ORIG",
                                    "submission_status": "AP",
                                    "submission_status_date": "20160411",
                                }
                            ],
                        }
                    ]
                },
            )
        if "api.fda.gov/drug/label.json" in str(request.url):
            return httpx.Response(
                200,
                json={"results": [{"indications_and_usage": ["Treatment of adults with CLL."]}]},
            )
        return httpx.Response(503)

    fda = FdaDrugsAtFdaAdapter(transport=httpx.MockTransport(handler))
    assert fda.official_url == FDA_DRUGSFDA_ABOUT_URL
    res = fda.fetch_recent_approvals(limit=5)
    assert res.sync_status == "synced"
    assert res.official_url == FDA_DRUGSFDA_ABOUT_URL
    assert len(res.records) == 1
    assert (
        res.records[0].approvals[0].official_source_url
        == "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo=208573"
    )

    cdsco = CdscoApprovalAdapter(
        transport=httpx.MockTransport(lambda req: httpx.Response(404))
    )
    assert cdsco.official_url == CDSCO_OFFICIAL_URL
    cdsco_res = cdsco.fetch_recent_approvals()
    assert cdsco_res.sync_status == "unavailable"
    assert cdsco_res.records == []


def test_ensure_default_sources_upgrades_legacy_urls_and_sanitizes_untrusted_db_links() -> None:
    db = _sqlite_session()
    try:
        # Simulate pre-18C stale DB rows
        legacy_fda = MedicationEvidenceSource(
            source_key="fda_drugsfda",
            source_name="Old FDA",
            jurisdiction="FDA",
            official_url="https://api.fda.gov/drug/drugsfda.json",
            sync_status="synced",
            records_synced_count=8,
        )
        legacy_label = MedicationEvidenceSource(
            source_key="fda_label",
            source_name="Old Label",
            jurisdiction="FDA",
            official_url="https://api.fda.gov/drug/label.json",
            sync_status="synced",
            records_synced_count=7,
        )
        legacy_cdsco = MedicationEvidenceSource(
            source_key="cdsco_approvals",
            source_name="Old CDSCO",
            jurisdiction="CDSCO",
            official_url="https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approval_new_Drug/",
            sync_status="unavailable",
            records_synced_count=0,
        )
        db.add_all([legacy_fda, legacy_label, legacy_cdsco])
        db.commit()

        ensure_default_sources(db)
        statuses = {s.source_key: s for s in get_sources_status(db)}
        assert statuses["fda_drugsfda"].official_url == FDA_DRUGSFDA_ABOUT_URL
        assert statuses["fda_drugsfda"].documentation_url == FDA_DRUGSFDA_DOCS_URL
        assert statuses["fda_drugsfda"].sync_status == "synced"
        assert statuses["fda_drugsfda"].records_synced_count == 8
        assert statuses["fda_label"].official_url == FDA_LABEL_DOCS_URL
        assert statuses["cdsco_approvals"].official_url == CDSCO_OFFICIAL_URL

        # Inject a candidate whose DB approval row contains an untrusted domain -> sanitized to None
        cand = MedicationIntelligenceCandidate(
            canonical_key="ing:testpoisonurl",
            generic_name="TESTDRUG",
            brand_names_json=[],
            active_ingredient="testdrug",
            drug_class="Test",
            dosage_forms_json=[],
            routes_json=[],
            approved_indications_json=["Test"],
            approved_icd_prefixes_json=[],
            candidate_category="newly_approved_evidence_supported",
            in_trained_model_vocab=False,
            model_ranking_status="unavailable_out_of_vocab",
            provenance_type="verified_regulatory_evidence",
            is_synthetic=False,
            evidence_completeness_status="complete",
        )
        db.add(cand)
        db.flush()
        db.add(
            MedicationRegulatoryApproval(
                candidate_id=cand.candidate_id,
                source_id=legacy_fda.source_id,
                jurisdiction="FDA",
                approval_status="newly_approved",
                verification_status="verified_official",
                application_or_doc_ref="NDA999999",
                official_source_url="https://evil.example.org/phish",
                document_reference="Spoofed Row",
                evidence_excerpt="Test",
                retrieved_at_utc=datetime.now(timezone.utc),
            )
        )
        db.commit()

        detail = get_unified_candidate_detail(db, cand.candidate_id, registry=None)
        assert detail.model_score is None
        assert detail.regulatory_approvals[0].official_source_url is None
        assert detail.regulatory_approvals[0].link_scope == "unavailable"
    finally:
        db.close()
