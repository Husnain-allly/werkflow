"""Draft replies and their audit trail, in Postgres.

State machine:  pending --approve--> approved
                pending --reject---> rejected
Only `approved` drafts may ever be sent. Approved/rejected drafts are final: a second
decision raises, so a reply cannot be silently changed after review.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from psycopg.types.json import Jsonb

SCHEMA = """
CREATE TABLE IF NOT EXISTS drafts (
    id           BIGSERIAL PRIMARY KEY,
    ticket_id    TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    draft_text   TEXT NOT NULL,
    final_text   TEXT,
    answerable   BOOLEAN NOT NULL,
    gated        BOOLEAN NOT NULL,
    citations    JSONB NOT NULL DEFAULT '[]',
    model        TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at   TIMESTAMPTZ,
    reviewer     TEXT,
    note         TEXT
);
CREATE INDEX IF NOT EXISTS drafts_ticket_idx ON drafts (ticket_id, created_at DESC);
CREATE TABLE IF NOT EXISTS audit_log (
    id        BIGSERIAL PRIMARY KEY,
    draft_id  BIGINT NOT NULL REFERENCES drafts(id) ON DELETE CASCADE,
    action    TEXT NOT NULL,
    actor     TEXT NOT NULL,
    at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    details   JSONB NOT NULL DEFAULT '{}'
);
"""

COLUMNS = "id, ticket_id, status, draft_text, final_text, answerable, gated, citations, model, created_at, decided_at, reviewer, note"


class DraftStateError(Exception):
    """Raised when a decision is made on a draft that is not pending."""


@dataclass
class Draft:
    id: int
    ticket_id: str
    status: str
    draft_text: str
    final_text: str | None
    answerable: bool
    gated: bool
    citations: list
    model: str
    created_at: datetime
    decided_at: datetime | None
    reviewer: str | None
    note: str | None


class DraftStore:
    def __init__(self, conn):
        self.conn = conn
        conn.execute(SCHEMA)

    def _audit(self, draft_id: int, action: str, actor: str, details: dict | None = None) -> None:
        self.conn.execute(
            "INSERT INTO audit_log (draft_id, action, actor, details) VALUES (%s, %s, %s, %s)",
            (draft_id, action, actor, Jsonb(details or {})),
        )

    def create(self, ticket_id: str, draft_text: str, answerable: bool, gated: bool, citations: list, model: str) -> Draft:
        row = self.conn.execute(
            f"INSERT INTO drafts (ticket_id, draft_text, answerable, gated, citations, model) "
            f"VALUES (%s, %s, %s, %s, %s, %s) RETURNING {COLUMNS}",
            (ticket_id, draft_text, answerable, gated, Jsonb(citations), model),
        ).fetchone()
        draft = Draft(*row)
        self._audit(draft.id, "created", "system", {"model": model, "answerable": answerable, "gated": gated})
        return draft

    def get(self, draft_id: int) -> Draft | None:
        row = self.conn.execute(f"SELECT {COLUMNS} FROM drafts WHERE id = %s", (draft_id,)).fetchone()
        return Draft(*row) if row else None

    def for_ticket(self, ticket_id: str) -> list[Draft]:
        rows = self.conn.execute(
            f"SELECT {COLUMNS} FROM drafts WHERE ticket_id = %s ORDER BY created_at DESC", (ticket_id,)
        ).fetchall()
        return [Draft(*r) for r in rows]

    def latest_status(self) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT DISTINCT ON (ticket_id) ticket_id, status FROM drafts ORDER BY ticket_id, created_at DESC"
        ).fetchall()
        return dict(rows)

    def _decide(self, draft_id: int, status: str, reviewer: str, final_text: str | None, note: str | None) -> Draft:
        # Conditional update: only a pending draft can change, even under concurrent requests.
        row = self.conn.execute(
            f"UPDATE drafts SET status = %s, final_text = %s, note = %s, reviewer = %s, decided_at = now() "
            f"WHERE id = %s AND status = 'pending' RETURNING {COLUMNS}",
            (status, final_text, note, reviewer, draft_id),
        ).fetchone()
        if row is None:
            existing = self.get(draft_id)
            if existing is None:
                raise KeyError(draft_id)
            raise DraftStateError(f"draft {draft_id} is already {existing.status}")
        draft = Draft(*row)
        details = {"edited": final_text is not None and final_text != draft.draft_text} if status == "approved" else {"note": note}
        self._audit(draft_id, status, reviewer, details)
        return draft

    def approve(self, draft_id: int, reviewer: str, final_text: str | None = None) -> Draft:
        draft = self.get(draft_id)
        if draft is None:
            raise KeyError(draft_id)
        return self._decide(draft_id, "approved", reviewer, (final_text or draft.draft_text).strip(), None)

    def reject(self, draft_id: int, reviewer: str, note: str) -> Draft:
        if not note.strip():
            raise ValueError("a rejection needs a note explaining why")
        return self._decide(draft_id, "rejected", reviewer, None, note.strip())

    def audit_trail(self, draft_id: int) -> list[dict]:
        rows = self.conn.execute(
            "SELECT action, actor, at, details FROM audit_log WHERE draft_id = %s ORDER BY at, id", (draft_id,)
        ).fetchall()
        return [{"action": a, "actor": b, "at": c.isoformat(), "details": d} for a, b, c, d in rows]


class MemoryDraftStore:
    """Same behaviour as DraftStore, kept in process memory (hosted demo: resets on restart).

    Thread-safe (FastAPI runs sync endpoints in a thread pool). Keeps at most `max_drafts`;
    the oldest are dropped first so a public demo cannot grow without bound.
    """

    def __init__(self, max_drafts: int = 2000):
        self._lock = threading.Lock()
        self._drafts: dict[int, Draft] = {}
        self._audit: dict[int, list[dict]] = {}
        self._next_id = 1
        self.max_drafts = max_drafts

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _log(self, draft_id: int, action: str, actor: str, details: dict | None = None) -> None:
        self._audit.setdefault(draft_id, []).append(
            {"action": action, "actor": actor, "at": self._now().isoformat(), "details": details or {}}
        )

    def create(self, ticket_id: str, draft_text: str, answerable: bool, gated: bool, citations: list, model: str) -> Draft:
        with self._lock:
            d = Draft(self._next_id, ticket_id, "pending", draft_text, None, answerable, gated, list(citations), model,
                      self._now(), None, None, None)
            self._next_id += 1
            self._drafts[d.id] = d
            self._log(d.id, "created", "system", {"model": model, "answerable": answerable, "gated": gated})
            while len(self._drafts) > self.max_drafts:
                oldest = next(iter(self._drafts))
                self._drafts.pop(oldest)
                self._audit.pop(oldest, None)
            return d

    def get(self, draft_id: int) -> Draft | None:
        return self._drafts.get(draft_id)

    def for_ticket(self, ticket_id: str) -> list[Draft]:
        return sorted((d for d in list(self._drafts.values()) if d.ticket_id == ticket_id), key=lambda d: d.id, reverse=True)

    def latest_status(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for d in sorted(list(self._drafts.values()), key=lambda d: d.id):
            out[d.ticket_id] = d.status
        return out

    def _decide(self, draft_id: int, status: str, reviewer: str, final_text: str | None, note: str | None) -> Draft:
        with self._lock:
            d = self._drafts.get(draft_id)
            if d is None:
                raise KeyError(draft_id)
            if d.status != "pending":
                raise DraftStateError(f"draft {draft_id} is already {d.status}")
            d = replace(d, status=status, final_text=final_text, note=note, reviewer=reviewer, decided_at=self._now())
            self._drafts[draft_id] = d
            details = {"edited": final_text is not None and final_text != d.draft_text} if status == "approved" else {"note": note}
            self._log(draft_id, status, reviewer, details)
            return d

    def approve(self, draft_id: int, reviewer: str, final_text: str | None = None) -> Draft:
        d = self.get(draft_id)
        if d is None:
            raise KeyError(draft_id)
        return self._decide(draft_id, "approved", reviewer, (final_text or d.draft_text).strip(), None)

    def reject(self, draft_id: int, reviewer: str, note: str) -> Draft:
        if not note.strip():
            raise ValueError("a rejection needs a note explaining why")
        return self._decide(draft_id, "rejected", reviewer, None, note.strip())

    def audit_trail(self, draft_id: int) -> list[dict]:
        return list(self._audit.get(draft_id, []))
