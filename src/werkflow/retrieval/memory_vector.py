"""In-memory vector retriever: same interface as VectorRetriever, no database.

For the hosted demo, where there is no Postgres. Exact (brute-force) cosine search over
all chunk embeddings: 86,670 x 384 floats is ~130 MB and one query takes ~10-20 ms on CPU,
so an approximate index is not needed at this size.

Files (written by scripts/export_vectors.py):
  <dir>/<model>.npy           float16 [n_chunks, dim], L2-normalised
  <dir>/chunks.jsonl.gz       one [chunk_id, doc_id, chunk_idx, text] per line, same order
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np


def load_chunks(directory: Path) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    ids, docs, idxs, texts = [], [], [], []
    with gzip.open(directory / "chunks.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            cid, doc_id, idx, text = json.loads(line)
            ids.append(cid)
            docs.append(doc_id)
            idxs.append(idx)
            texts.append(text)
    return np.array(ids, dtype=np.int64), docs, np.array(idxs, dtype=np.int32), texts


class MemoryVectorRetriever:
    def __init__(self, directory: str | Path, model_key: str = "bge-small-en", chunks_per_doc_k: int = 5, embedder=None):
        directory = Path(directory)
        if embedder is None:
            from werkflow.embeddings import Embedder

            embedder = Embedder(model_key)
        self.embedder = embedder
        self.chunks_per_doc_k = chunks_per_doc_k
        self.ids, self.doc_ids, self.chunk_idx, self.texts = load_chunks(directory)
        emb = np.load(directory / f"{model_key}.npy").astype(np.float32)
        if len(emb) != len(self.ids):
            raise ValueError(f"{len(emb)} embeddings but {len(self.ids)} chunks")
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        self.emb = emb
        self.row_of = {int(c): i for i, c in enumerate(self.ids)}
        self.rows_of_doc: dict[str, list[int]] = {}
        for i, d in enumerate(self.doc_ids):
            self.rows_of_doc.setdefault(d, []).append(i)

    def search_chunks(self, query: str, n: int) -> list[tuple[int, str, float]]:
        """Top-n chunks as (chunk_id, doc_id, cosine similarity), best first."""
        q = np.asarray(self.embedder.embed_queries([query])[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        scores = self.emb @ q
        n = min(n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(self.ids[i]), self.doc_ids[i], float(scores[i])) for i in top]

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        best: dict[str, float] = {}
        for _, doc_id, score in self.search_chunks(query, k * self.chunks_per_doc_k):
            best.setdefault(doc_id, score)
        return list(best.items())[:k]

    def passage_rows(self, doc_ids: list[str], lead_chunks: int, chunk_ids: list[int]) -> list[tuple[str, int, str]]:
        rows = {i for d in doc_ids for i in self.rows_of_doc.get(d, []) if self.chunk_idx[i] < lead_chunks}
        rows |= {self.row_of[c] for c in chunk_ids if c in self.row_of}
        return [(self.doc_ids[i], int(self.chunk_idx[i]), self.texts[i]) for i in sorted(rows)]
