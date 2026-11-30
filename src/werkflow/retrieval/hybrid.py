"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).

RRF combines rankings, not raw scores, so BM25 scores (unbounded) and cosine
similarities (0..1) don't need to be normalized against each other.
score(doc) = sum over retrievers of 1 / (rrf_k + rank)
"""

from __future__ import annotations


def rrf(rankings: list[list[str]], rrf_k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridRetriever:
    def __init__(self, retrievers: list, candidates: int = 100, rrf_k: int = 60):
        self.retrievers = retrievers
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        rankings = [[d for d, _ in r.search(query, k=self.candidates)] for r in self.retrievers]
        return rrf(rankings, self.rrf_k)[:k]
