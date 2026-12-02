"""Pieces used by the hosted demo: in-memory vectors and store, Groq client, rate limiter."""

import gzip
import json

import numpy as np
import pytest

from werkflow.api.ratelimit import RateLimiter
from werkflow.llm import OpenAICompatLLM
from werkflow.retrieval.memory_vector import MemoryVectorRetriever
from werkflow.store import DraftStateError, MemoryDraftStore


class FakeEmbedder:
    def embed_queries(self, texts):
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)


@pytest.fixture
def vec_dir(tmp_path):
    emb = np.array([[0.1, 1, 0], [1, 0.1, 0], [0.9, 0, 0.4], [0, 0, 1]], dtype=np.float16)
    np.save(tmp_path / "m.npy", emb)
    rows = [[10, "a", 0, "a0"], [11, "b", 0, "b0"], [12, "b", 1, "b1"], [13, "c", 0, "c0"]]
    with gzip.open(tmp_path / "chunks.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return tmp_path


def test_memory_vector_ranks_by_cosine(vec_dir):
    r = MemoryVectorRetriever(vec_dir, "m", embedder=FakeEmbedder())
    hits = r.search_chunks("q", 3)
    assert [h[0] for h in hits] == [11, 12, 10]
    assert hits[0][2] == pytest.approx(0.995, abs=1e-2)
    assert [d for d, _ in r.search("q", k=2)] == ["b", "a"]
    assert r.passage_rows(["b"], 1, [13]) == [("b", 0, "b0"), ("c", 0, "c0")]


def test_memory_store_state_machine():
    s = MemoryDraftStore(max_drafts=2)
    d = s.create("T1", "draft", True, False, [{"doc_id": "x"}], "m")
    assert s.latest_status() == {"T1": "pending"}
    s.approve(d.id, "alice", "edited")
    with pytest.raises(DraftStateError):
        s.reject(d.id, "bob", "no")
    assert [e["action"] for e in s.audit_trail(d.id)] == ["created", "approved"]
    assert s.audit_trail(d.id)[1]["details"] == {"edited": True}
    with pytest.raises(ValueError):
        s.reject(s.create("T2", "x", True, False, [], "m").id, "bob", " ")
    s.create("T3", "x", True, False, [], "m")
    assert s.get(d.id) is None  # oldest dropped beyond max_drafts


def test_rate_limiter():
    t = [0.0]
    rl = RateLimiter(per_client=2, window_s=60, daily=3, clock=lambda: t[0])
    assert rl.check("a") is None and rl.check("a") is None
    assert "wait" in rl.check("a")
    assert rl.check("b") is None
    assert "today" in rl.check("c")
    t[0] = 86401
    assert rl.check("a") is None


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_openai_compat_retries_then_parses(monkeypatch):
    calls = []
    replies = [
        FakeResponse(429, headers={"retry-after": "0"}),
        FakeResponse(200, {"choices": [{"message": {"content": "ANSWERABLE: yes"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}),
    ]

    def fake_post(url, json, headers, timeout):
        calls.append((url, json))
        return replies.pop(0)

    monkeypatch.setattr("werkflow.llm.requests.post", fake_post)
    monkeypatch.setattr("werkflow.llm.time.sleep", lambda s: None)
    res = OpenAICompatLLM("m", "key").chat_text("sys", "user")
    assert res.data["text"] == "ANSWERABLE: yes" and (res.prompt_tokens, res.output_tokens) == (5, 2)
    assert len(calls) == 2 and calls[0][0].endswith("/chat/completions") and calls[0][1]["model"] == "m"
