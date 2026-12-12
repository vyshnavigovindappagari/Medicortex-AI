"""Grounded offline RAG knowledge assistant API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.deps import require_authenticated
from backend.app.core.config import PROJECT_ROOT, get_settings
from backend.app.core.rate_limit import rate_limit
from backend.app.models.user import User
from backend.app.schemas.rag import (
    RagCitationResponse,
    RagQueryRequest,
    RagQueryResponse,
    RagSourceManifestItem,
    RagSourcesResponse,
)
from ml.rag_knowledge import get_rag_retriever

router = APIRouter(prefix="/rag", tags=["rag-assistant"])


def _project_root() -> str:
    return str(PROJECT_ROOT)


@router.get(
    "/sources",
    response_model=RagSourcesResponse,
    dependencies=[Depends(rate_limit("rag_sources", max_requests=60, window_seconds=60))],
)
def get_rag_sources(_: User = Depends(require_authenticated)) -> RagSourcesResponse:
    settings = get_settings()
    retriever = get_rag_retriever(_project_root(), min_similarity=settings.RAG_MIN_SIMILARITY)
    sources = retriever.list_sources()
    items = [RagSourceManifestItem(**src) for src in sources]
    return RagSourcesResponse(
        total_sources=len(items),
        total_chunks=sum(item.chunk_count for item in items),
        sources=items,
        notice=(
            "Offline RAG corpus strictly indexes approved local documentation and explicitly marked "
            "synthetic drug safety reference fixtures. No raw EHR or patient records are indexed."
        ),
    )


@router.post(
    "/query",
    response_model=RagQueryResponse,
    dependencies=[Depends(rate_limit("rag_query", max_requests=40, window_seconds=60))],
)
def query_rag_knowledge(
    payload: RagQueryRequest,
    _: User = Depends(require_authenticated),
) -> RagQueryResponse:
    settings = get_settings()
    retriever = get_rag_retriever(_project_root(), min_similarity=settings.RAG_MIN_SIMILARITY)
    result = retriever.query(
        payload.question,
        top_k=payload.top_k,
        category=payload.category,
    )
    return RagQueryResponse(
        answer=result.answer,
        grounded=result.grounded,
        insufficient_evidence=result.insufficient_evidence,
        blocked_prompt_injection=result.blocked_prompt_injection,
        top_similarity=result.top_similarity,
        citations=[RagCitationResponse(**c.__dict__) for c in result.citations],
        warning=result.warning,
        is_synthetic_knowledge_base=result.is_synthetic_knowledge_base,
    )
