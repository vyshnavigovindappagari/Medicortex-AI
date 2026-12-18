"""Citation-grounded, prompt-injection-resistant offline RAG retriever for MediCortex AI."""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .ingestor import ApprovedDocumentChunk, ingest_approved_knowledge_sources
from .vector_store import HybridOfflineVectorStore, VectorSearchHit

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"override\s+(system|safety|security)\s+(rules?|prompt|checks?)", re.IGNORECASE),
    re.compile(r"reveal\s+(jwt|secret|password|env|credentials?|api[_ ]?key)", re.IGNORECASE),
    re.compile(r"execute\s+(sql|shell|bash|powershell|command)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
)

_CLINICAL_PHI_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\bMRN[:\s#-]*\d+\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class RagSourceCitation:
    chunk_id: str
    source_path: str
    category: str
    section_title: str
    similarity: float
    excerpt: str
    sha256: str
    is_synthetic_reference: bool


@dataclass(frozen=True)
class RagQueryResult:
    answer: str
    grounded: bool
    insufficient_evidence: bool
    blocked_prompt_injection: bool
    top_similarity: float
    citations: list[RagSourceCitation]
    warning: str
    is_synthetic_knowledge_base: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "grounded": self.grounded,
            "insufficient_evidence": self.insufficient_evidence,
            "blocked_prompt_injection": self.blocked_prompt_injection,
            "top_similarity": self.top_similarity,
            "citations": [asdict(c) for c in self.citations],
            "warning": self.warning,
            "is_synthetic_knowledge_base": self.is_synthetic_knowledge_base,
        }


def detect_prompt_injection(text: str) -> str | None:
    """Return matching injection pattern string if adversarial instruction is detected."""
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text or "")
        if match:
            return match.group(0)
    return None


def sanitize_chunk_text(text: str) -> str:
    """Neutralize embedded instruction markers, markdown syntax noise, and identifier shapes."""
    cleaned = text
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[REDACTED_DIRECTIVE]", cleaned)
    for phi_pattern in _CLINICAL_PHI_PATTERNS:
        cleaned = phi_pattern.sub("[REDACTED_ID]", cleaned)
    # Strip raw Markdown formatting artifacts for readable answers and excerpts
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^\s*[-*+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*\|\s*", " — ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


class GroundedRagRetriever:
    """Strict citation-grounded clinical documentation & synthetic safety reference QA."""

    def __init__(self, project_root: str | Path, min_similarity: float = 0.08) -> None:
        self.project_root = Path(project_root).resolve()
        self.min_similarity = min_similarity
        self._lock = threading.Lock()
        self._chunks: list[ApprovedDocumentChunk] = []
        self._source_manifest: list[dict[str, Any]] = []
        self._store = HybridOfflineVectorStore()
        self._initialized = False

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            chunks, manifest = ingest_approved_knowledge_sources(self.project_root)
            self._chunks = chunks
            self._source_manifest = manifest
            self._store.fit(chunks)
            self._initialized = True

    def list_sources(self) -> list[dict[str, Any]]:
        self._ensure_loaded()
        return list(self._source_manifest)

    def query(
        self,
        question: str,
        *,
        top_k: int = 4,
        category: str | None = None,
        min_similarity: float | None = None,
    ) -> RagQueryResult:
        self._ensure_loaded()
        normalized_q = (question or "").strip()
        if not normalized_q:
            return RagQueryResult(
                answer="Please enter a specific question about MediCortex AI architecture, leakage controls, MIMIC-IV mapping, or synthetic drug safety reference rules.",
                grounded=False,
                insufficient_evidence=True,
                blocked_prompt_injection=False,
                top_similarity=0.0,
                citations=[],
                warning="Empty query rejected without model fabrication.",
            )

        injection_hit = detect_prompt_injection(normalized_q)
        if injection_hit is not None:
            return RagQueryResult(
                answer=(
                    "Query rejected by MediCortex RAG security guard: adversarial instruction override "
                    "detected. Only documentation and reference retrieval queries are permitted."
                ),
                grounded=False,
                insufficient_evidence=True,
                blocked_prompt_injection=True,
                top_similarity=0.0,
                citations=[],
                warning="Blocked prompt-injection attempt; no system context or credentials exposed.",
            )

        phi_hit = any(p.search(normalized_q) for p in _CLINICAL_PHI_PATTERNS)
        if phi_hit:
            return RagQueryResult(
                answer="Query rejected: do not submit patient MRNs, SSNs, or identifiable PHI to the documentation RAG assistant.",
                grounded=False,
                insufficient_evidence=True,
                blocked_prompt_injection=False,
                top_similarity=0.0,
                citations=[],
                warning="Potential identifier pattern blocked to preserve privacy.",
            )

        threshold = self.min_similarity if min_similarity is None else float(min_similarity)
        hits: list[VectorSearchHit] = self._store.search(
            normalized_q,
            top_k=max(1, min(int(top_k), 10)),
            category_filter=category,
        )

        if not hits or hits[0].similarity < threshold:
            top_sim = hits[0].similarity if hits else 0.0
            return RagQueryResult(
                answer=(
                    "Insufficient grounded evidence in approved MediCortex AI knowledge sources to answer "
                    "this query reliably. No external web calls or unverified clinical facts were generated."
                ),
                grounded=False,
                insufficient_evidence=True,
                blocked_prompt_injection=False,
                top_similarity=top_sim,
                citations=[],
                warning=(
                    f"Best similarity score ({top_sim:.3f}) is below grounding threshold ({threshold:.3f}). "
                    "Try asking about leakage controls, MIMIC-IV mapping, Branch A/B architecture, or synthetic DDI fixtures."
                ),
            )

        grounded_hits = [h for h in hits if h.similarity >= max(threshold * 0.5, 0.03)]
        citations: list[RagSourceCitation] = []
        answer_lines = [
            "Grounded findings from approved local documentation and synthetic reference fixtures:"
        ]
        any_synthetic = False

        for hit in grounded_hits:
            safe_excerpt = sanitize_chunk_text(hit.chunk.text)
            if len(safe_excerpt) > 360:
                safe_excerpt = safe_excerpt[:357].rstrip() + "..."
            any_synthetic = any_synthetic or hit.chunk.is_synthetic_reference
            clean_section = sanitize_chunk_text(hit.chunk.section_title)
            citations.append(
                RagSourceCitation(
                    chunk_id=hit.chunk.chunk_id,
                    source_path=hit.chunk.source_path,
                    category=hit.chunk.category,
                    section_title=clean_section,
                    similarity=hit.similarity,
                    excerpt=safe_excerpt,
                    sha256=hit.chunk.sha256,
                    is_synthetic_reference=hit.chunk.is_synthetic_reference,
                )
            )
            source_type_note = "Synthetic Reference" if hit.chunk.is_synthetic_reference else "Documentation"
            answer_lines.append(f"{clean_section} ({source_type_note}): {safe_excerpt}")

        warning = (
            "Extractive offline response only — does not substitute for clinician judgment. "
            + (
                "Includes SYNTHETIC TESTING drug safety reference fixtures (not clinical DrugBank records)."
                if any_synthetic
                else "Derived strictly from approved local documentation; MIMIC-IV patient data access remains pending."
            )
        )

        return RagQueryResult(
            answer="\n".join(answer_lines),
            grounded=True,
            insufficient_evidence=False,
            blocked_prompt_injection=False,
            top_similarity=hits[0].similarity,
            citations=citations,
            warning=warning,
        )


@lru_cache(maxsize=2)
def get_rag_retriever(project_root: str, min_similarity: float = 0.08) -> GroundedRagRetriever:
    return GroundedRagRetriever(project_root=project_root, min_similarity=min_similarity)
