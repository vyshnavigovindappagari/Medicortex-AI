"""Pydantic schemas for grounded offline clinical knowledge RAG endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RagQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    category: str | None = Field(default=None, max_length=80)


class RagCitationResponse(BaseModel):
    chunk_id: str
    source_path: str
    category: str
    section_title: str
    similarity: float
    excerpt: str
    sha256: str
    is_synthetic_reference: bool


class RagQueryResponse(BaseModel):
    answer: str
    grounded: bool
    insufficient_evidence: bool
    blocked_prompt_injection: bool
    top_similarity: float
    citations: list[RagCitationResponse]
    warning: str
    is_synthetic_knowledge_base: bool = True


class RagSourceManifestItem(BaseModel):
    source_path: str
    category: str
    chunk_count: int
    is_synthetic_reference: bool
    sha256: str


class RagSourcesResponse(BaseModel):
    total_sources: int
    total_chunks: int
    sources: list[RagSourceManifestItem]
    notice: str
