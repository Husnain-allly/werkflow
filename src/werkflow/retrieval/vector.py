"""Dense (embedding) retriever over chunks in pgvector, aggregated to documents."""

from __future__ import annotations

from werkflow.db import connect
from werkflow.embeddings import Embedder, table_name


class VectorRetriever:
    def __init__(self, model_key: str = "bge-small-en", chunks_per_doc_k: int = 5, ef_search: int = 200):
        self.embedder = Embedder(model_key)
        self.table = table_name(model_key)
        self.chunks_per_doc_k = chunks_per_doc_k
        self.conn = connect()
        # ef_search must be >= number of rows we ask for, or HNSW returns fewer results.
        self.conn.execute(f"SET hnsw.ef_search = {ef_search}")

    def search_chunks(self, query: str, n: int) -> list[tuple[int, str, float]]:
        """Top-n chunks as (chunk_id, doc_id, cosine similarity), best first."""
        q = self.embedder.embed_queries([query])[0]
        rows = self.conn.execute(
            f"""
            SELECT nn.chunk_id, c.doc_id, 1 - nn.dist AS score
            FROM (
                SELECT chunk_id, embedding <=> %s AS dist
                FROM {self.table}
                ORDER BY embedding <=> %s
                LIMIT %s
            ) nn
            JOIN chunks c ON c.id = nn.chunk_id
            ORDER BY nn.dist
            """,
            (q, q, n),
        ).fetchall()
        return [(cid, doc_id, float(s)) for cid, doc_id, s in rows]

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        # A document's score is its best-matching chunk.
        best: dict[str, float] = {}
        for _, doc_id, score in self.search_chunks(query, k * self.chunks_per_doc_k):
            best.setdefault(doc_id, score)
        return list(best.items())[:k]

    def passage_rows(self, doc_ids: list[str], lead_chunks: int, chunk_ids: list[int]) -> list[tuple[str, int, str]]:
        """(doc_id, chunk_idx, text) for the first `lead_chunks` chunks of each doc plus the given chunk ids."""
        return self.conn.execute(
            """
            SELECT doc_id, chunk_idx, text FROM chunks
            WHERE (doc_id = ANY(%s) AND chunk_idx < %s) OR id = ANY(%s)
            """,
            (doc_ids, lead_chunks, chunk_ids),
        ).fetchall()
