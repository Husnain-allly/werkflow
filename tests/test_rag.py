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
