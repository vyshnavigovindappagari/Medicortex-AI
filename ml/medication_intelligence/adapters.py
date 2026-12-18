"""Official regulatory medication intelligence adapters (FDA Drugs@FDA & CDSCO).

Never invents regulatory approvals, indications, or clinical claims.
If an external source is unreachable or restricted, returns `sync_status='unavailable'`
with explicit failure diagnostics so the application continues functioning cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import httpx

from ml.data_pipeline.medication_normalizer import normalize_drug_name

from .url_validation import validate_official_source_url

FDA_DRUGSFDA_API_URL = "https://api.fda.gov/drug/drugsfda.json"
FDA_LABEL_API_URL = "https://api.fda.gov/drug/label.json"
FDA_DRUGSFDA_ABOUT_URL = "https://www.fda.gov/drugs/drug-approvals-and-databases/about-drugsfda"
FDA_DRUGSFDA_DOCS_URL = "https://open.fda.gov/apis/drug/drugsfda/"
FDA_LABEL_DOCS_URL = "https://open.fda.gov/apis/drug/label/"
FDA_DAF_OVERVIEW_URL = "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo="
CDSCO_OFFICIAL_URL = "https://cdsco.gov.in/opencms/opencms/en/Approval_new/Approved-New-Drugs/"

_NON_DIGIT_RE = re.compile(r"\D+")


@dataclass(frozen=True)
class RegulatoryApprovalRecord:
    """Normalized regulatory approval claim from a single verified jurisdiction."""

    jurisdiction: str  # 'FDA' | 'CDSCO'
    approval_status: str  # 'newly_approved' | 'previously_approved' | 'unknown'
    verification_status: str  # 'verified_official' | 'unverified' | 'unavailable'
    approval_date: date | None
    application_or_doc_ref: str
    official_source_url: str
    document_reference: str
    evidence_excerpt: str
    retrieved_at_utc: datetime
    source_key: str


@dataclass
class NormalizedMedicineEvidence:
    """Canonical normalized candidate evidence gathered from official regulatory feeds."""

    canonical_key: str
    generic_name: str
    active_ingredient: str
    brand_names: list[str] = field(default_factory=list)
    drug_class: str | None = None
    rxnorm_cui: str | None = None
    dosage_forms: list[str] = field(default_factory=list)
    routes: list[str] = field(default_factory=list)
    approved_indications: list[str] = field(default_factory=list)
    approved_icd_prefixes: list[str] = field(default_factory=list)
    contraindications_summary: str = ""
    interactions_summary: str = ""
    approvals: list[RegulatoryApprovalRecord] = field(default_factory=list)


@dataclass
class SourceSyncResult:
    """Result of synchronizing one external/verified regulatory medication source."""

    source_key: str
    source_name: str
    jurisdiction: str
    official_url: str
    sync_status: str  # 'synced' | 'unavailable' | 'stale'
    attempted_at_utc: datetime
    successful_sync_at_utc: datetime | None
    records: list[NormalizedMedicineEvidence] = field(default_factory=list)
    error_message: str | None = None


def build_canonical_key(
    *,
    active_ingredient: str | None = None,
    generic_name: str | None = None,
    rxnorm_cui: str | None = None,
) -> str:
    """Build deterministic canonical key for deduplicating medicines across sources."""
    norm_ing = normalize_drug_name(active_ingredient or generic_name or "")
    if norm_ing:
        return f"ing:{norm_ing}"
    if rxnorm_cui and str(rxnorm_cui).strip():
        return f"rxnorm:{str(rxnorm_cui).strip().lower()}"
    raw = re.sub(r"[^a-z0-9]+", "_", (generic_name or "unknown").lower()).strip("_")
    return f"name:{raw or 'unknown'}"


def _parse_fda_yyyymmdd(raw: str | None) -> date | None:
    if not raw:
        return None
    cleaned = str(raw).strip()
    if len(cleaned) == 8 and cleaned.isdigit():
        try:
            return date(int(cleaned[:4]), int(cleaned[4:6]), int(cleaned[6:8]))
        except ValueError:
            return None
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        return None


def _classify_approval_recency(approval_date: date | None, reference_today: date | None = None) -> str:
    if approval_date is None:
        return "unknown"
    ref = reference_today or datetime.now(timezone.utc).date()
    age_days = (ref - approval_date).days
    if age_days <= 730:
        return "newly_approved"
    return "previously_approved"


class FdaDrugsAtFdaAdapter:
    """Official U.S. FDA Drugs@FDA & DailyMed/OpenFDA Label API adapter."""

    source_key = "fda_drugsfda"
    source_name = "U.S. FDA Drugs@FDA (Official Approvals Database)"
    jurisdiction = "FDA"
    official_url = FDA_DRUGSFDA_ABOUT_URL
    api_endpoint_url = FDA_DRUGSFDA_API_URL

    def __init__(
        self,
        *,
        api_key: str = "",
        timeout_seconds: float = 8.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def _fetch_label_details(
        self, client: httpx.Client, application_number: str
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "search": f'openfda.application_number:"{application_number}"',
            "limit": 1,
        }
        if self.api_key:
            params["api_key"] = self.api_key
        try:
            resp = client.get(FDA_LABEL_API_URL, params=params)
            if resp.status_code != 200:
                return {}
            payload = resp.json()
            results = payload.get("results") or []
            return results[0] if results and isinstance(results[0], dict) else {}
        except Exception:
            return {}

    def fetch_recent_approvals(
        self,
        *,
        limit: int = 10,
        reference_today: date | None = None,
    ) -> SourceSyncResult:
        """Query official openFDA Drugs@FDA approvals and normalize records safely."""
        now_utc = datetime.now(timezone.utc)
        params: dict[str, Any] = {
            "search": 'submissions.submission_type:"ORIG" AND submissions.submission_status:"AP"',
            "sort": "submissions.submission_status_date:desc",
            "limit": max(1, min(int(limit), 25)),
        }
        if self.api_key:
            params["api_key"] = self.api_key

        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                transport=self.transport,
                headers={"Accept": "application/json", "User-Agent": "MediCortex-AI/1.0"},
            ) as client:
                resp = client.get(self.api_endpoint_url, params=params)
                if resp.status_code != 200:
                    return SourceSyncResult(
                        source_key=self.source_key,
                        source_name=self.source_name,
                        jurisdiction=self.jurisdiction,
                        official_url=self.official_url,
                        sync_status="unavailable",
                        attempted_at_utc=now_utc,
                        successful_sync_at_utc=None,
                        error_message=f"FDA API returned HTTP {resp.status_code}.",
                    )
                data = resp.json()
                raw_results = data.get("results")
                if not isinstance(raw_results, list):
                    return SourceSyncResult(
                        source_key=self.source_key,
                        source_name=self.source_name,
                        jurisdiction=self.jurisdiction,
                        official_url=self.official_url,
                        sync_status="unavailable",
                        attempted_at_utc=now_utc,
                        successful_sync_at_utc=None,
                        error_message="Unexpected openFDA response schema ('results' missing).",
                    )

                records: list[NormalizedMedicineEvidence] = []
                for entry in raw_results:
                    if not isinstance(entry, dict):
                        continue
                    app_no = str(entry.get("application_number") or "").strip()
                    if not app_no:
                        continue

                    openfda = entry.get("openfda") or {}
                    products = entry.get("products") or []
                    submissions = entry.get("submissions") or []

                    generic_list = openfda.get("generic_name") or []
                    brand_list = openfda.get("brand_name") or []
                    subst_list = openfda.get("substance_name") or []
                    pharm_class_list = openfda.get("pharm_class_epc") or []
                    rxcui_list = openfda.get("rxcui") or []

                    # Fall back to products[] active_ingredients when openfda is sparse
                    prod_ingredients: list[str] = []
                    dosage_forms: list[str] = []
                    routes: list[str] = []
                    for prod in products:
                        if not isinstance(prod, dict):
                            continue
                        if prod.get("brand_name"):
                            brand_list.append(str(prod["brand_name"]))
                        if prod.get("dosage_form"):
                            dosage_forms.append(str(prod["dosage_form"]).strip())
                        if prod.get("route"):
                            routes.append(str(prod["route"]).strip())
                        for ai in prod.get("active_ingredients") or []:
                            if isinstance(ai, dict) and ai.get("name"):
                                prod_ingredients.append(str(ai["name"]).strip())

                    active_ingredient = (
                        str(subst_list[0]).strip()
                        if subst_list
                        else (
                            prod_ingredients[0]
                            if prod_ingredients
                            else (str(generic_list[0]).strip() if generic_list else "")
                        )
                    )
                    generic_name = (
                        str(generic_list[0]).strip() if generic_list else active_ingredient
                    )
                    if not active_ingredient and not generic_name:
                        continue

                    orig_dates: list[date] = []
                    for sub in submissions:
                        if not isinstance(sub, dict):
                            continue
                        if (
                            str(sub.get("submission_type") or "").upper() == "ORIG"
                            and str(sub.get("submission_status") or "").upper() == "AP"
                        ):
                            parsed = _parse_fda_yyyymmdd(sub.get("submission_status_date"))
                            if parsed is not None:
                                orig_dates.append(parsed)
                    approval_date = max(orig_dates) if orig_dates else None

                    label_data = self._fetch_label_details(client, app_no)
                    indications_raw = label_data.get("indications_and_usage") or []
                    contra_raw = label_data.get("contraindications") or []
                    ddi_raw = label_data.get("drug_interactions") or []

                    indications = [
                        str(item).strip()[:600]
                        for item in indications_raw[:2]
                        if str(item).strip()
                    ]
                    contra_summary = (
                        str(contra_raw[0]).strip()[:800] if contra_raw else ""
                    )
                    ddi_summary = str(ddi_raw[0]).strip()[:800] if ddi_raw else ""

                    appl_digits = _NON_DIGIT_RE.sub("", app_no)
                    raw_doc_url = f"{FDA_DAF_OVERVIEW_URL}{appl_digits}" if appl_digits else ""
                    official_doc_url = validate_official_source_url(raw_doc_url) or ""
                    canonical_key = build_canonical_key(
                        active_ingredient=active_ingredient,
                        generic_name=generic_name,
                        rxnorm_cui=str(rxcui_list[0]) if rxcui_list else None,
                    )
                    approval_rec = RegulatoryApprovalRecord(
                        jurisdiction="FDA",
                        approval_status=_classify_approval_recency(
                            approval_date, reference_today=reference_today
                        ),
                        verification_status="verified_official",
                        approval_date=approval_date,
                        application_or_doc_ref=app_no,
                        official_source_url=official_doc_url,
                        document_reference=f"Drugs@FDA Application {app_no}",
                        evidence_excerpt=(
                            indications[0][:300]
                            if indications
                            else f"Official openFDA Drugs@FDA ORIG approval record ({app_no})."
                        ),
                        retrieved_at_utc=now_utc,
                        source_key=self.source_key,
                    )
                    records.append(
                        NormalizedMedicineEvidence(
                            canonical_key=canonical_key,
                            generic_name=generic_name,
                            active_ingredient=active_ingredient or generic_name,
                            brand_names=sorted({str(b).strip() for b in brand_list if str(b).strip()}),
                            drug_class=str(pharm_class_list[0]).strip() if pharm_class_list else None,
                            rxnorm_cui=str(rxcui_list[0]).strip() if rxcui_list else None,
                            dosage_forms=sorted(set(dosage_forms)),
                            routes=sorted(set(routes)),
                            approved_indications=indications,
                            approved_icd_prefixes=[],
                            contraindications_summary=contra_summary,
                            interactions_summary=ddi_summary,
                            approvals=[approval_rec],
                        )
                    )

                return SourceSyncResult(
                    source_key=self.source_key,
                    source_name=self.source_name,
                    jurisdiction=self.jurisdiction,
                    official_url=self.official_url,
                    sync_status="synced",
                    attempted_at_utc=now_utc,
                    successful_sync_at_utc=now_utc,
                    records=deduplicate_normalized_medicines(records),
                )
        except Exception as exc:
            return SourceSyncResult(
                source_key=self.source_key,
                source_name=self.source_name,
                jurisdiction=self.jurisdiction,
                official_url=self.official_url,
                sync_status="unavailable",
                attempted_at_utc=now_utc,
                successful_sync_at_utc=None,
                error_message=f"FDA Drugs@FDA source unreachable ({type(exc).__name__}).",
            )


class CdscoApprovalAdapter:
    """Official CDSCO (India) New Drug Approval adapter without scraping or fabrication."""

    source_key = "cdsco_approvals"
    source_name = "CDSCO Official Approved New Drugs Registry"
    jurisdiction = "CDSCO"
    official_url = CDSCO_OFFICIAL_URL

    def __init__(
        self,
        *,
        verified_export_path: Path | None = None,
        timeout_seconds: float = 8.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.verified_export_path = verified_export_path
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def fetch_recent_approvals(
        self,
        *,
        reference_today: date | None = None,
    ) -> SourceSyncResult:
        """Read verified CDSCO snapshot if supplied, or probe official CDSCO portal safely."""
        now_utc = datetime.now(timezone.utc)

        if self.verified_export_path and self.verified_export_path.is_file():
            try:
                raw = json.loads(self.verified_export_path.read_text(encoding="utf-8"))
                rows = raw.get("approvals", []) if isinstance(raw, dict) else []
                if not isinstance(rows, list):
                    raise ValueError("Invalid CDSCO verified snapshot structure ('approvals' list expected).")
                records: list[NormalizedMedicineEvidence] = []
                for item in rows:
                    if not isinstance(item, dict):
                        continue
                    active_ing = str(item.get("active_ingredient") or "").strip()
                    generic = str(item.get("generic_name") or active_ing).strip()
                    doc_ref = str(item.get("document_reference") or "").strip()
                    raw_src_url = str(item.get("official_source_url") or "").strip()
                    src_url = validate_official_source_url(raw_src_url) or ""
                    if not active_ing or not doc_ref:
                        continue
                    parsed_date = _parse_fda_yyyymmdd(item.get("approval_date"))
                    app_status = _classify_approval_recency(parsed_date, reference_today=reference_today)
                    key = build_canonical_key(
                        active_ingredient=active_ing,
                        generic_name=generic,
                        rxnorm_cui=item.get("rxnorm_cui"),
                    )
                    records.append(
                        NormalizedMedicineEvidence(
                            canonical_key=key,
                            generic_name=generic,
                            active_ingredient=active_ing,
                            brand_names=[str(b).strip() for b in item.get("brand_names", []) if str(b).strip()],
                            drug_class=item.get("drug_class"),
                            rxnorm_cui=item.get("rxnorm_cui"),
                            dosage_forms=[str(d).strip() for d in item.get("dosage_forms", []) if str(d).strip()],
                            routes=[str(r).strip() for r in item.get("routes", []) if str(r).strip()],
                            approved_indications=[
                                str(ind).strip() for ind in item.get("approved_indications", []) if str(ind).strip()
                            ],
                            approved_icd_prefixes=[
                                str(pfx).strip() for pfx in item.get("approved_icd_prefixes", []) if str(pfx).strip()
                            ],
                            contraindications_summary=str(item.get("contraindications_summary") or "").strip(),
                            interactions_summary=str(item.get("interactions_summary") or "").strip(),
                            approvals=[
                                RegulatoryApprovalRecord(
                                    jurisdiction="CDSCO",
                                    approval_status=app_status,
                                    verification_status="verified_official",
                                    approval_date=parsed_date,
                                    application_or_doc_ref=doc_ref,
                                    official_source_url=src_url,
                                    document_reference=doc_ref,
                                    evidence_excerpt=str(item.get("evidence_excerpt") or "").strip(),
                                    retrieved_at_utc=now_utc,
                                    source_key=self.source_key,
                                )
                            ],
                        )
                    )
                return SourceSyncResult(
                    source_key=self.source_key,
                    source_name=self.source_name,
                    jurisdiction=self.jurisdiction,
                    official_url=self.official_url,
                    sync_status="synced",
                    attempted_at_utc=now_utc,
                    successful_sync_at_utc=now_utc,
                    records=deduplicate_normalized_medicines(records),
                )
            except Exception as exc:
                return SourceSyncResult(
                    source_key=self.source_key,
                    source_name=self.source_name,
                    jurisdiction=self.jurisdiction,
                    official_url=self.official_url,
                    sync_status="unavailable",
                    attempted_at_utc=now_utc,
                    successful_sync_at_utc=None,
                    error_message=f"Verified CDSCO snapshot invalid: {type(exc).__name__}.",
                )

        # Probe official CDSCO endpoint gently (never scrape restricted PDFs or fabricate records)
        try:
            with httpx.Client(
                timeout=self.timeout_seconds,
                transport=self.transport,
                headers={"User-Agent": "MediCortex-AI/1.0"},
            ) as client:
                resp = client.get(self.official_url)
                if resp.status_code != 200:
                    return SourceSyncResult(
                        source_key=self.source_key,
                        source_name=self.source_name,
                        jurisdiction=self.jurisdiction,
                        official_url=self.official_url,
                        sync_status="unavailable",
                        attempted_at_utc=now_utc,
                        successful_sync_at_utc=None,
                        error_message=f"CDSCO portal returned HTTP {resp.status_code}; structured API feed unavailable.",
                    )
                # Official portal returns HTML/PDF links rather than structured JSON API
                return SourceSyncResult(
                    source_key=self.source_key,
                    source_name=self.source_name,
                    jurisdiction=self.jurisdiction,
                    official_url=self.official_url,
                    sync_status="unavailable",
                    attempted_at_utc=now_utc,
                    successful_sync_at_utc=None,
                    error_message=(
                        "CDSCO does not provide a machine-readable JSON API; configure a verified "
                        "official CDSCO snapshot via CDSCO_VERIFIED_PATH to import structured CDSCO approvals."
                    ),
                )
        except Exception as exc:
            return SourceSyncResult(
                source_key=self.source_key,
                source_name=self.source_name,
                jurisdiction=self.jurisdiction,
                official_url=self.official_url,
                sync_status="unavailable",
                attempted_at_utc=now_utc,
                successful_sync_at_utc=None,
                error_message=f"CDSCO source unreachable ({type(exc).__name__}).",
            )


def deduplicate_normalized_medicines(
    records: list[NormalizedMedicineEvidence],
) -> list[NormalizedMedicineEvidence]:
    """Merge duplicate regulatory records sharing canonical normalized active ingredient key."""
    merged: dict[str, NormalizedMedicineEvidence] = {}
    for rec in records:
        existing = merged.get(rec.canonical_key)
        if existing is None:
            merged[rec.canonical_key] = NormalizedMedicineEvidence(
                canonical_key=rec.canonical_key,
                generic_name=rec.generic_name,
                active_ingredient=rec.active_ingredient,
                brand_names=list(dict.fromkeys(rec.brand_names)),
                drug_class=rec.drug_class,
                rxnorm_cui=rec.rxnorm_cui,
                dosage_forms=list(dict.fromkeys(rec.dosage_forms)),
                routes=list(dict.fromkeys(rec.routes)),
                approved_indications=list(dict.fromkeys(rec.approved_indications)),
                approved_icd_prefixes=list(dict.fromkeys(rec.approved_icd_prefixes)),
                contraindications_summary=rec.contraindications_summary,
                interactions_summary=rec.interactions_summary,
                approvals=list(rec.approvals),
            )
            continue

        existing.brand_names = sorted(set(existing.brand_names) | set(rec.brand_names))
        existing.dosage_forms = sorted(set(existing.dosage_forms) | set(rec.dosage_forms))
        existing.routes = sorted(set(existing.routes) | set(rec.routes))
        existing.approved_indications = list(
            dict.fromkeys([*existing.approved_indications, *rec.approved_indications])
        )
        existing.approved_icd_prefixes = list(
            dict.fromkeys([*existing.approved_icd_prefixes, *rec.approved_icd_prefixes])
        )
        if not existing.drug_class and rec.drug_class:
            existing.drug_class = rec.drug_class
        if not existing.rxnorm_cui and rec.rxnorm_cui:
            existing.rxnorm_cui = rec.rxnorm_cui
        if not existing.contraindications_summary and rec.contraindications_summary:
            existing.contraindications_summary = rec.contraindications_summary
        if not existing.interactions_summary and rec.interactions_summary:
            existing.interactions_summary = rec.interactions_summary

        seen_approvals = {
            (a.jurisdiction, a.application_or_doc_ref) for a in existing.approvals
        }
        for app in rec.approvals:
            sig = (app.jurisdiction, app.application_or_doc_ref)
            if sig not in seen_approvals:
                existing.approvals.append(app)
                seen_approvals.add(sig)

    return list(merged.values())
