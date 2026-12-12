"""Offline deterministic hybrid TF-IDF + SVD L2-normalized vector index for MediCortex AI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .ingestor import ApprovedDocumentChunk


@dataclass(frozen=True)
class VectorSearchHit:
    chunk: ApprovedDocumentChunk
    similarity: float
    lexical_score: float
    semantic_score: float


class HybridOfflineVectorStore:
    """Offline scikit-learn hybrid sparse/dense retriever requiring zero external network calls."""

    def __init__(self, svd_components: int = 48, random_state: int = 42) -> None:
        self.svd_components = svd_components
        self.random_state = random_state
        self._chunks: list[ApprovedDocumentChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._tfidf_matrix = None
        self._dense_matrix: np.ndarray | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def fit(self, chunks: list[ApprovedDocumentChunk]) -> None:
        self._chunks = list(chunks)
        if not self._chunks:
            self._vectorizer = None
            self._svd = None
            self._tfidf_matrix = None
            self._dense_matrix = None
            return

        corpus = [f"{c.section_title}\n{c.category}\n{c.text}" for c in self._chunks]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8192,
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

        n_docs, n_terms = self._tfidf_matrix.shape
        n_comp = min(self.svd_components, max(1, min(n_docs, n_terms) - 1))
        if n_comp >= 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            dense = self._svd.fit_transform(self._tfidf_matrix)
            self._dense_matrix = normalize(dense, norm="l2")
        else:
            self._svd = None
            self._dense_matrix = None

    def search(
        self,
        query: str,
        top_k: int = 4,
        category_filter: str | None = None,
    ) -> list[VectorSearchHit]:
        if not self._chunks or self._vectorizer is None or self._tfidf_matrix is None:
            return []

        q_vec = self._vectorizer.transform([query])
        if q_vec.nnz == 0:
            # Zero vocabulary overlap with approved corpus -> no ungrounded hits.
            return []

        lexical_scores = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
        if self._svd is not None and self._dense_matrix is not None:
            q_dense = normalize(self._svd.transform(q_vec), norm="l2")
            semantic_scores = np.clip((self._dense_matrix @ q_dense.T).ravel(), 0.0, 1.0)
            combined = 0.65 * lexical_scores + 0.35 * semantic_scores
        else:
            semantic_scores = lexical_scores
            combined = lexical_scores

        ordered = np.argsort(-combined)
        hits: list[VectorSearchHit] = []
        for idx in ordered:
            chunk = self._chunks[int(idx)]
            if category_filter and chunk.category != category_filter:
                continue
            score = float(combined[int(idx)])
            if score <= 0.0:
                continue
            hits.append(
                VectorSearchHit(
                    chunk=chunk,
                    similarity=round(score, 6),
                    lexical_score=round(float(lexical_scores[int(idx)]), 6),
                    semantic_score=round(float(semantic_scores[int(idx)]), 6),
                )
            )
            if len(hits) >= top_k:
                break
        return hits
