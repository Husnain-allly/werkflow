import uuid

import pytest


@pytest.fixture
def db_conn():
    """A real Postgres connection in a throwaway schema (skipped if the DB is not running)."""
    from werkflow.db import connect

    try:
        conn = connect()
    except Exception:
        pytest.skip("Postgres not reachable (docker compose up -d)")
    schema = f"test_{uuid.uuid4().hex[:8]}"
    conn.execute(f"CREATE SCHEMA {schema}")
    conn.execute(f"SET search_path TO {schema}, public")
    yield conn
    conn.execute(f"DROP SCHEMA {schema} CASCADE")
    conn.close()
