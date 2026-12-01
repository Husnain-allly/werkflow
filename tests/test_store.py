import pytest

from werkflow.store import DraftStateError, DraftStore


def make(store, **kw):
    args = dict(ticket_id="T1", draft_text="Hello, do X.", answerable=True, gated=False,
                citations=[{"doc_id": "d1"}], model="fake")
    args.update(kw)
    return store.create(**args)


def test_new_draft_is_pending_and_audited(db_conn):
    store = DraftStore(db_conn)
    d = make(store)
    assert d.status == "pending" and d.final_text is None
    assert [e["action"] for e in store.audit_trail(d.id)] == ["created"]


def test_approve_with_edit_keeps_original_draft(db_conn):
    store = DraftStore(db_conn)
    d = make(store)
    a = store.approve(d.id, "alice", final_text="Hello, please do X and Y.")
    assert a.status == "approved" and a.reviewer == "alice"
    assert a.draft_text == "Hello, do X." and a.final_text == "Hello, please do X and Y."
    trail = store.audit_trail(d.id)
    assert trail[-1]["action"] == "approved" and trail[-1]["details"]["edited"] is True


def test_decisions_are_final(db_conn):
    store = DraftStore(db_conn)
    d = make(store)
    store.reject(d.id, "bob", note="wrong product")
    with pytest.raises(DraftStateError):
        store.approve(d.id, "alice")
    with pytest.raises(DraftStateError):
        store.reject(d.id, "alice", note="again")


def test_reject_requires_note(db_conn):
    store = DraftStore(db_conn)
    d = make(store)
    with pytest.raises(ValueError):
        store.reject(d.id, "bob", note="   ")
    assert store.get(d.id).status == "pending"


def test_unknown_draft(db_conn):
    store = DraftStore(db_conn)
    with pytest.raises(KeyError):
        store.approve(999999, "alice")


def test_latest_status_per_ticket(db_conn):
    store = DraftStore(db_conn)
    first = make(store, ticket_id="T9")
    store.reject(first.id, "bob", note="redo")
    make(store, ticket_id="T9")
    assert store.latest_status()["T9"] == "pending"
