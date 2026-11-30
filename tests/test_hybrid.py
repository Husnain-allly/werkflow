from werkflow.retrieval.hybrid import rrf


def test_rrf_rewards_agreement():
    fused = [d for d, _ in rrf([["a", "b", "c"], ["b", "a", "d"]])]
    assert fused[:2] == ["a", "b"] or fused[:2] == ["b", "a"]
    assert set(fused) == {"a", "b", "c", "d"}


def test_rrf_doc_in_both_lists_beats_doc_in_one():
    fused = dict(rrf([["x", "y"], ["z", "y"]]))
    assert fused["y"] > fused["z"]
