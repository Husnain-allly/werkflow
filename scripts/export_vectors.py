"""Export chunks + embeddings from pgvector to files for the hosted demo (no database).

Usage: python scripts/export_vectors.py --model bge-small-en
Writes data/deploy/<model>.npy (float16) and data/deploy/chunks.jsonl.gz.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from werkflow.db import connect
from werkflow.embeddings import MODELS, table_name

OUT = Path(__file__).resolve().parents[1] / "data" / "deploy"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bge-small-en", choices=list(MODELS))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    conn = connect()
    rows = conn.execute(
        f"SELECT c.id, c.doc_id, c.chunk_idx, c.text, e.embedding::text FROM chunks c "
        f"JOIN {table_name(args.model)} e ON e.chunk_id = c.id ORDER BY c.id"
    ).fetchall()
    emb = np.array([json.loads(r[4]) for r in rows], dtype=np.float16)
    np.save(OUT / f"{args.model}.npy", emb)
    with gzip.open(OUT / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for cid, doc_id, idx, text, _ in rows:
            f.write(json.dumps([cid, doc_id, idx, text]) + "\n")
    print(f"{len(rows)} chunks, embeddings {emb.shape} -> {OUT}")


if __name__ == "__main__":
    main()
