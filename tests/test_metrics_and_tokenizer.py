import pytest

from werkflow.eval.metrics import recall_at_k, reciprocal_rank
from werkflow.retrieval.bm25 import tokenize


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert recall_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert recall_at_k(["a", "b"], {"a", "z"}, 2) == 0.5
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"c"}, k=2) == 0.0
    assert reciprocal_rank([], {"a"}) == 0.0


def test_tokenizer_keeps_versions_and_codes():
    tokens = tokenize("Error E42 after upgrade to Streams 4.1.1.1 on WAS-8.5")
    assert "4.1.1.1" in tokens
    assert "e42" in tokens
    assert "was-8.5" in tokens
    assert "to" not in tokens
