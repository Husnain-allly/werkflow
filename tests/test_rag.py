from werkflow.eval.answer_metrics import token_f1
from werkflow.rag import Passage, RagPipeline, format_user_prompt, resolve_citations
from werkflow.llm import LLMResult


def test_token_f1():
    assert token_f1("restart the server", "restart the server") == 1.0
    assert token_f1("", "x") == 0.0
    assert 0 < token_f1("restart the app server", "restart the server") < 1


def test_resolve_citations_dedups_and_flags_invalid():
    ps = [Passage(1, "docA", "a"), Passage(2, "docA", "b"), Passage(3, "docB", "c")]
    assert resolve_citations([1, 2, 3, 9], ps) == (["docA", "docB"], [9])


def test_prompt_numbers_sources():
    text = format_user_prompt("why?", [Passage(1, "d1", "foo")])
    assert "[1] (document d1)" in text and text.endswith("why?")


class FakeLLM:
    def __init__(self, data):
        self.data = data

    def chat_json(self, system, user, schema):
        return LLMResult(self.data, 10, 5, 0.1)


class FakePipeline(RagPipeline):
    def select_passages(self, question):
        return [Passage(1, "docA", "text")]


def test_answerable_with_empty_answer_counts_as_abstention():
    rag = FakePipeline(None, None, prompt="v1", llm=FakeLLM({"answerable": True, "answer": " ", "citations": [1]}))
    out = rag.answer("q")
    assert out.answerable is False and out.cited_doc_ids == []


def test_answer_maps_citations_to_docs():
    rag = FakePipeline(None, None, prompt="v1", llm=FakeLLM({"answerable": True, "answer": "do X", "citations": [1]}))
    out = rag.answer("q")
    assert out.answerable and out.cited_doc_ids == ["docA"]


def test_parse_labelled_reply_yes():
    from werkflow.rag import parse_labelled_reply

    text = "CHECK: Source 1 matches.\nANSWERABLE: yes\nANSWER: Set it with\nstreamtool setproperty\nCITATIONS: 1, 3"
    d = parse_labelled_reply(text)
    assert d["answerable"] is True
    assert d["answer"] == "Set it with\nstreamtool setproperty"
    assert d["citations"] == [1, 3]


def test_parse_labelled_reply_no_and_markdown_bold():
    from werkflow.rag import parse_labelled_reply

    d = parse_labelled_reply("**CHECK:** none match\n**ANSWERABLE:** No\n**ANSWER:**\n**CITATIONS:**")
    assert d["answerable"] is False and d["citations"] == [] and d["answer"] == ""


def test_parse_garbage_is_abstention():
    from werkflow.rag import parse_labelled_reply

    assert parse_labelled_reply("I am not sure.")["answerable"] is False


def test_gate_blocks_llm_when_confidence_low(monkeypatch):
    import werkflow.gate as gate_mod
    from werkflow.gate import FEATURES, Gate

    monkeypatch.setattr(gate_mod, "retrieval_features", lambda q, b, v: {f: 0.0 for f in FEATURES})
    n = len(FEATURES)

    class ExplodingLLM:
        def chat_json(self, *a):
            raise AssertionError("LLM must not be called when the gate blocks")

        chat_text = chat_json

    low = Gate([0.0] * n, [1.0] * n, [0.0] * n, intercept=-5.0, threshold=0.5)  # p ~ 0.007
    out = FakePipeline(None, None, ExplodingLLM(), gate=low, gate_retrievers=(None, None)).answer("q")
    assert out.gated and not out.answerable and out.gate_probability < 0.5

    high = Gate([0.0] * n, [1.0] * n, [0.0] * n, intercept=5.0, threshold=0.5)
    ok = FakeLLM({"answerable": True, "answer": "do X", "citations": [1]})
    out = FakePipeline(None, None, ok, prompt="v1", gate=high, gate_retrievers=(None, None)).answer("q")
    assert out.answerable and not out.gated


def test_gate_roundtrip(tmp_path):
    from werkflow.gate import FEATURES, Gate

    n = len(FEATURES)
    g = Gate([1.0] * n, [2.0] * n, [0.5] * n, 0.1, 0.4)
    g.save(tmp_path / "g.json")
    assert Gate.load(tmp_path / "g.json") == g
