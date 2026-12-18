"""Verified regulatory medication intelligence and knowledge graph extension (Phase 17)."""

from .adapters import (
    CDSCO_OFFICIAL_URL,
    FDA_DRUGSFDA_ABOUT_URL,
    FDA_DRUGSFDA_API_URL,
    FDA_DRUGSFDA_DOCS_URL,
    FDA_LABEL_API_URL,
    FDA_LABEL_DOCS_URL,
    CdscoApprovalAdapter,
    FdaDrugsAtFdaAdapter,
    NormalizedMedicineEvidence,
    RegulatoryApprovalRecord,
    SourceSyncResult,
    build_canonical_key,
    deduplicate_normalized_medicines,
)
from .graph_extension import (
    ALLOWED_KG_RELATION_TYPES,
    KgEdgeSpec,
    assert_out_of_vocab_not_scored,
    build_kg_edges_for_candidate,
    validate_kg_edge_spec,
)
from .url_validation import (
    APPROVED_OFFICIAL_DOMAINS,
    is_valid_official_source_url,
    validate_official_source_url,
)

__all__ = [
    "ALLOWED_KG_RELATION_TYPES",
    "APPROVED_OFFICIAL_DOMAINS",
    "CDSCO_OFFICIAL_URL",
    "FDA_DRUGSFDA_ABOUT_URL",
    "FDA_DRUGSFDA_API_URL",
    "FDA_DRUGSFDA_DOCS_URL",
    "FDA_LABEL_API_URL",
    "FDA_LABEL_DOCS_URL",
    "CdscoApprovalAdapter",
    "FdaDrugsAtFdaAdapter",
    "KgEdgeSpec",
    "NormalizedMedicineEvidence",
    "RegulatoryApprovalRecord",
    "SourceSyncResult",
    "assert_out_of_vocab_not_scored",
    "build_canonical_key",
    "build_kg_edges_for_candidate",
    "deduplicate_normalized_medicines",
    "is_valid_official_source_url",
    "validate_kg_edge_spec",
    "validate_official_source_url",
]
