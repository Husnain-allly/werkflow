"""Chunk the TechQA corpus, embed with a local model, store in Postgres/pgvector.

Usage:
    python scripts/index_vectors.py --model bge-small-en

Resumable: chunks already embedded for this model are skipped.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tqdm import tqdm

from werkflow.chunking import chunk_document
from werkflow.data.techqa import load_corpus
from werkflow.db import connect, create_schema, create_vector_index
from werkflow.embeddings import MODELS, Embedder, table_name

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "techqa"
BLOCK = 4096


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bge-small-en", choices=list(MODELS))
    args = p.parse_args()
    table = table_name(args.model)

    conn = connect()
    create_schema(conn, table, MODELS[args.model].dim)

    # 1. chunks (shared by all models)
    if conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0:
        docs = load_corpus(RAW)
        chunks = [c for d in docs for c in chunk_document(d)]
        print(f"inserting {len(chunks)} chunks from {len(docs)} docs")
        with conn.cursor() as cur, cur.copy("COPY chunks (doc_id, chunk_idx, text) FROM STDIN") as cp:
            for c in chunks:
                cp.write_row((c.doc_id, c.index, c.text.replace("\x00", "")))

    # 2. embeddings for chunks this model has not seen yet
    todo = conn.execute(
        f"SELECT c.id, c.text FROM chunks c LEFT JOIN {table} e ON e.chunk_id = c.id "
        "WHERE e.chunk_id IS NULL ORDER BY c.id"
    ).fetchall()
    print(f"{len(todo)} chunks to embed with {MODELS[args.model].name}")
    if todo:
        embedder = Embedder(args.model)
        t0 = time.perf_counter()
        for start in tqdm(range(0, len(todo), BLOCK), unit="block"):
            block = todo[start : start + BLOCK]
            vecs = embedder.embed_docs([t for _, t in block])
            with conn.cursor() as cur, cur.copy(
                f"COPY {table} (chunk_id, embedding) FROM STDIN WITH (FORMAT BINARY)"
            ) as cp:
                cp.set_types(["int8", "vector"])
                for (cid, _), v in zip(block, vecs):
                    cp.write_row((cid, v))
        print(f"embedded in {time.perf_counter() - t0:.0f}s")

    print("building HNSW index ...")
    t0 = time.perf_counter()
    create_vector_index(conn, table)
    print(f"index ready in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
