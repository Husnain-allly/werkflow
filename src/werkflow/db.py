"""Postgres + pgvector access. One embedding table per model, so models can be compared."""

from __future__ import annotations

import os

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_URL = "postgresql://werkflow:werkflow@localhost:5433/werkflow"


def connect() -> psycopg.Connection:
    conn = psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def create_schema(conn: psycopg.Connection, table: str, dim: int) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id        BIGSERIAL PRIMARY KEY,
            doc_id    TEXT NOT NULL,
            chunk_idx INT  NOT NULL,
            text      TEXT NOT NULL,
            UNIQUE (doc_id, chunk_idx)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            chunk_id  BIGINT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
            embedding vector({dim}) NOT NULL
        )
        """
    )


def create_vector_index(conn: psycopg.Connection, table: str) -> None:
    # HNSW = approximate nearest-neighbour graph; cosine distance on normalized vectors.
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
    )
