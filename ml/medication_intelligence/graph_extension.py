"""Knowledge Graph extension helpers preserving frozen GraphSAGE vocabulary boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .adapters import NormalizedMedicineEvidence
from .url_validation import validate_official_source_url

ALLOWED_KG_RELATION_TYPES: frozenset[str] = frozenset(
    {
        "medication_active_ingredient",
        "medication_approved_indication",
        "medication_drug_class",
        "medication_drug_interaction",
        "medication_contraindication",
        "medication_regulatory_approval",
        "medication_evidence_source",
    }
)


@dataclass(frozen=True)
class KgEdgeSpec:
    """Validated provenance-tracked edge ready for database graph persistence."""

    relation_type: str
    target_node_type: str
    target_node_key: str
    target_node_label: str
    provenance_source: str
    evidence_url: str | None
    is_synthetic: bool
    is_verified: bool
    metadata_json: dict[str, Any] = field(default_factory=dict)


def validate_kg_edge_spec(edge: KgEdgeSpec) -> None:
    """Enforce strict graph schema and provenance invariants."""
    if edge.relation_type not in ALLOWED_KG_RELATION_TYPES:
        raise ValueError(f"Unsupported medication KG relation_type '{edge.relation_type}'.")
    if not edge.target_node_key or not edge.target_node_key.strip():
        raise ValueError("KG target_node_key must be non-empty.")
    if not edge.target_node_label or not edge.target_node_label.strip():
        raise ValueError("KG target_node_label must be non-empty.")
    if not edge.provenance_source or not edge.provenance_source.strip():
        raise ValueError("KG edge must retain explicit provenance_source.")
    if edge.is_synthetic and edge.is_verified:
        raise ValueError("Synthetic fixtures cannot be flagged as verified regulatory evidence.")


def assert_out_of_vocab_not_scored(
    *,
    ingredient_id: int | None,
    trained_medication_vocab: Mapping[int, int],
    model_score: float | None,
) -> None:
    """Guard guaranteeing out-of-vocab new medicines never receive fabricated GraphSAGE scores."""
    in_vocab = ingredient_id is not None and int(ingredient_id) in trained_medication_vocab
    if not in_vocab and model_score is not None:
        raise ValueError(
            "Out-of-vocabulary medicine cannot be assigned a GraphSAGE+BPR numerical score."
        )


def build_kg_edges_for_candidate(
    evidence: NormalizedMedicineEvidence,
    *,
    is_synthetic: bool = False,
) -> list[KgEdgeSpec]:
    """Convert normalized regulatory evidence into deduplicated, provenance-tracked KG edges."""
    raw_edges: list[KgEdgeSpec] = []
    raw_default_url = (
        evidence.approvals[0].official_source_url if evidence.approvals else None
    )
    default_url = validate_official_source_url(raw_default_url)
    default_prov = (
        evidence.approvals[0].source_key if evidence.approvals else "verified_regulatory_evidence"
    )
    is_verified = (not is_synthetic) and any(
        a.verification_status == "verified_official" for a in evidence.approvals
    )

    if evidence.active_ingredient.strip():
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_active_ingredient",
                target_node_type="active_ingredient",
                target_node_key=evidence.canonical_key,
                target_node_label=evidence.active_ingredient.strip(),
                provenance_source=default_prov,
                evidence_url=default_url,
                is_synthetic=is_synthetic,
                is_verified=is_verified,
                metadata_json={"rxnorm_cui": evidence.rxnorm_cui},
            )
        )

    if evidence.drug_class and evidence.drug_class.strip():
        cls_key = f"class:{evidence.drug_class.strip().lower()[:120]}"
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_drug_class",
                target_node_type="drug_class",
                target_node_key=cls_key,
                target_node_label=evidence.drug_class.strip(),
                provenance_source=default_prov,
                evidence_url=default_url,
                is_synthetic=is_synthetic,
                is_verified=is_verified,
            )
        )

    for idx, ind in enumerate(evidence.approved_indications):
        cleaned = ind.strip()
        if not cleaned:
            continue
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_approved_indication",
                target_node_type="indication",
                target_node_key=f"ind:{evidence.canonical_key}:{idx}",
                target_node_label=cleaned[:500],
                provenance_source=default_prov,
                evidence_url=default_url,
                is_synthetic=is_synthetic,
                is_verified=is_verified,
                metadata_json={"icd_prefixes": evidence.approved_icd_prefixes},
            )
        )

    if evidence.interactions_summary.strip():
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_drug_interaction",
                target_node_type="drug_interaction",
                target_node_key=f"ddi:{evidence.canonical_key}",
                target_node_label=evidence.interactions_summary.strip()[:500],
                provenance_source=default_prov,
                evidence_url=default_url,
                is_synthetic=is_synthetic,
                is_verified=is_verified,
            )
        )

    if evidence.contraindications_summary.strip():
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_contraindication",
                target_node_type="contraindication",
                target_node_key=f"contra:{evidence.canonical_key}",
                target_node_label=evidence.contraindications_summary.strip()[:500],
                provenance_source=default_prov,
                evidence_url=default_url,
                is_synthetic=is_synthetic,
                is_verified=is_verified,
            )
        )

    for app in evidence.approvals:
        app_key = f"approval:{app.jurisdiction}:{app.application_or_doc_ref}"
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_regulatory_approval",
                target_node_type="regulatory_approval",
                target_node_key=app_key,
                target_node_label=f"{app.jurisdiction} — {app.document_reference} ({app.approval_status})",
                provenance_source=app.source_key,
                evidence_url=validate_official_source_url(app.official_source_url),
                is_synthetic=is_synthetic,
                is_verified=(not is_synthetic and app.verification_status == "verified_official"),
                metadata_json={
                    "jurisdiction": app.jurisdiction,
                    "approval_status": app.approval_status,
                    "approval_date": app.approval_date.isoformat() if app.approval_date else None,
                },
            )
        )
        raw_edges.append(
            KgEdgeSpec(
                relation_type="medication_evidence_source",
                target_node_type="evidence_source",
                target_node_key=f"src:{app.source_key}:{app.jurisdiction}",
                target_node_label=f"{app.source_key} ({app.jurisdiction})",
                provenance_source=app.source_key,
                evidence_url=validate_official_source_url(app.official_source_url),
                is_synthetic=is_synthetic,
                is_verified=(not is_synthetic and app.verification_status == "verified_official"),
            )
        )

    # Deduplicate by (relation_type, target_node_key, provenance_source) and validate every edge
    deduped: list[KgEdgeSpec] = []
    seen: set[tuple[str, str, str]] = set()
    for edge in raw_edges:
        validate_kg_edge_spec(edge)
        sig = (edge.relation_type, edge.target_node_key, edge.provenance_source)
        if sig not in seen:
            seen.add(sig)
            deduped.append(edge)
    return deduped
