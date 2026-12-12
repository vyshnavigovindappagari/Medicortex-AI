"""Offline clinical & documentation RAG knowledge module for MediCortex AI."""

from .ingestor import ApprovedDocumentChunk, ingest_approved_knowledge_sources
from .retriever import GroundedRagRetriever, RagQueryResult, RagSourceCitation, get_rag_retriever
from .vector_store import HybridOfflineVectorStore

__all__ = [
    "ApprovedDocumentChunk",
    "GroundedRagRetriever",
    "HybridOfflineVectorStore",
    "RagQueryResult",
    "RagSourceCitation",
    "get_rag_retriever",
    "ingest_approved_knowledge_sources",
]
