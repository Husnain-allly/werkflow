"""Second-stage reranking with a local cross-encoder.

Stage 1 (hybrid) is fast but scores question and document separately.
Stage 2 reads (question, passage) *together*, which is far more accurate but too slow
to run on 28k documents, so it only re-scores the top `candidates` documents.

Each candidate document is represented by a few passages: its first chunks (title,
abstract, problem statement) plus the chunks vector search matched. The document
score is its best passage score.
"""

from __future__ import annotations

from dataclasses import dataclass

RERANKERS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",  # 22M params, fast
    "bge-base": "BAAI/bge-reranker-base",  # 278M params, slower, stronger
}


@dataclass
class RerankStats:
    pairs: int = 0


class Reranker:
    def __init__(
        self,
        first_stage,
        vector,
        model_key: str = "minilm",
        candidates: int = 30,
        lead_chunks: int = 3,
        hit_chunks: int = 2,
        batch_size: int = 32,
    ):
        from sentence_transformers import CrossEncoder
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = CrossEncoder(RERANKERS[model_key], device=device, max_length=512)
        self.first_stage = first_stage
        self.vector = vector
        self.candidates = candidates
        self.lead_chunks = lead_chunks
        self.hit_chunks = hit_chunks
        self.batch_size = batch_size
        self.stats = RerankStats()

    def _passages(self, query: str, doc_ids: list[str]) -> list[tuple[str, str]]:
        hits: dict[str, list[int]] = {}
        for cid, doc_id, _ in self.vector.search_chunks(query, self.candidates * 5):
            if doc_id in doc_ids and len(hits.setdefault(doc_id, [])) < self.hit_chunks:
                hits[doc_id].append(cid)
        hit_ids = [c for ids in hits.values() for c in ids]
        rows = self.vector.conn.execute(
            """
            SELECT doc_id, text FROM chunks
            WHERE (doc_id = ANY(%s) AND chunk_idx < %s) OR id = ANY(%s)
            """,
            (doc_ids, self.lead_chunks, hit_ids),
        ).fetchall()
        return [(doc_id, text) for doc_id, text in rows]

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        doc_ids = [d for d, _ in self.first_stage.search(query, k=self.candidates)]
        passages = self._passages(query, doc_ids)
        if not passages:
            return []
        scores = self.model.predict(
            [(query, text) for _, text in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        self.stats.pairs += len(passages)
        best: dict[str, float] = {}
        for (doc_id, _), s in zip(passages, scores):
            best[doc_id] = max(best.get(doc_id, float("-inf")), float(s))
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)
        # Candidates the reranker could not score keep their first-stage order at the end.
        seen = {d for d, _ in ranked}
        ranked += [(d, float("-inf")) for d in doc_ids if d not in seen]
        return ranked[:k]
