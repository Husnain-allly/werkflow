import asyncio
import json

from werkflow.api.services import Services
from werkflow.mcp_server import build_server
from werkflow.rag import Passage, RagAnswer

DOC = "Title: Streams jobs ignore .bashrc - United States\n\nText: use streamtool setproperty " + "word " * 100


class FakeRetriever:
    def search(self, query, k=10):
        return [("d1", 0.9)][:k]


class FakeRag:
    retriever = FakeRetriever()

    def answer(self, q):
        return RagAnswer(True, "Use streamtool.", ["d1"], [Passage(1, "d1", DOC)], gate_probability=0.8)


def server():
    svc = Services(rag=FakeRag(), llm=None, store=None, documents={"d1": DOC}, tickets={})
    return build_server(lambda: svc)


def call(name, args):
    result = asyncio.run(server().call_tool(name, args))
    return result


def payload(result):
    if getattr(result, "structured_content", None) is not None:
        sc = result.structured_content
        return sc.get("result", sc)
    return json.loads(result.content[0].text)


def test_tools_are_read_only_and_no_write_tool_exists():
    tools = asyncio.run(server().list_tools())
    names = {t.name for t in tools}
    assert names == {"search_documentation", "read_document", "answer_question"}
    assert all(t.annotations and t.annotations.read_only_hint for t in tools)


def test_search_returns_titles_and_snippets():
    out = payload(call("search_documentation", {"query": "bashrc", "k": 3}))
    assert out[0]["doc_id"] == "d1" and out[0]["title"] == "Streams jobs ignore .bashrc"
    assert len(out[0]["snippet"].split()) <= 60


def test_read_unknown_document():
    assert "error" in payload(call("read_document", {"doc_id": "nope"}))


def test_answer_question_reports_citations():
    out = payload(call("answer_question", {"question": "env vars?"}))
    assert out["answerable"] and out["cited_documents"][0]["doc_id"] == "d1"
