import pytest
from fastapi.testclient import TestClient

from werkflow.api.app import create_app
from werkflow.api.services import Services, ticket_from_question
from werkflow.drafting import ESCALATION_TEMPLATE
from werkflow.llm import LLMResult
from werkflow.rag import Passage, RagAnswer
from werkflow.store import DraftStore

DOC = "Title: Streams 4.1.1.1 jobs do not inherit .bashrc - United States\n\nText: use streamtool setproperty"


class FakeRag:
    def answer(self, question):
        if "unknown" in question:
            return RagAnswer(False, "", [], [], gated=True, gate_probability=0.1)
        p = Passage(1, "d1", DOC)
        return RagAnswer(True, "Use streamtool setproperty.", ["d1"], [p], evidence="[1] matches",
                         gate_probability=0.9, llm_seconds=0.1)


class FakeLLM:
    model = "fake-llm"

    def __init__(self):
        self.calls = 0

    def chat_text(self, system, user):
        self.calls += 1
        return LLMResult({"text": "Hello,\n\n1. Run streamtool setproperty (see technote d1)."}, 10, 5, 0.1)


@pytest.fixture
def client(db_conn):
    tickets = {
        "DEV_1": ticket_from_question("DEV_1", "Env vars missing after upgrade?\n\nDetails here"),
        "DEV_2": ticket_from_question("DEV_2", "Something unknown\n\nNo docs for this"),
    }
    llm = FakeLLM()
    svc = Services(rag=FakeRag(), llm=llm, store=DraftStore(db_conn), documents={"d1": DOC}, tickets=tickets)
    with TestClient(create_app(svc)) as c:
        c.llm = llm
        yield c


def test_ask_returns_cited_sources(client):
    r = client.post("/api/ask", json={"question": "env vars after upgrade?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answerable"] and body["sources"][0]["cited"]
    assert body["sources"][0]["title"] == "Streams 4.1.1.1 jobs do not inherit .bashrc"


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_draft_then_approve_flow(client):
    assert client.get("/api/tickets").json()[0]["status"] == "new"
    r = client.post("/api/tickets/DEV_1/draft")
    assert r.status_code == 200
    draft = r.json()["draft"]
    assert draft["status"] == "pending" and draft["citations"][0]["doc_id"] == "d1"
    assert client.get("/api/tickets").json()[0]["status"] == "pending"

    r = client.post(f"/api/drafts/{draft['id']}/approve", json={"reviewer": "alice", "final_text": "Edited reply"})
    assert r.status_code == 200 and r.json()["final_text"] == "Edited reply"
    # Decisions are final.
    assert client.post(f"/api/drafts/{draft['id']}/reject", json={"reviewer": "bob", "note": "x"}).status_code == 409
    actions = [e["action"] for e in client.get(f"/api/drafts/{draft['id']}/audit").json()]
    assert actions == ["created", "approved"]


def test_abstention_uses_template_without_llm(client):
    r = client.post("/api/tickets/DEV_2/draft")
    draft = r.json()["draft"]
    assert draft["draft_text"] == ESCALATION_TEMPLATE and not draft["answerable"] and draft["gated"]
    assert client.llm.calls == 0  # no LLM call when the pipeline abstained


def test_not_found(client):
    assert client.get("/api/tickets/NOPE").status_code == 404
    assert client.get("/api/documents/NOPE").status_code == 404
    assert client.post("/api/drafts/999999/approve", json={"reviewer": "a"}).status_code == 404


def test_document_viewer(client):
    r = client.get("/api/documents/d1")
    assert r.status_code == 200 and "streamtool" in r.json()["text"]


def test_ticket_stats(client):
    assert client.get("/api/tickets/stats").json() == {"total": 2, "new": 2, "pending": 0, "approved": 0, "rejected": 0}
    client.post("/api/tickets/DEV_1/draft")
    stats = client.get("/api/tickets/stats").json()
    assert stats["pending"] == 1 and stats["new"] == 1
