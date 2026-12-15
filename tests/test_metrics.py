import pytest

from rag.metrics import evaluate, mrr_at_k, ndcg_at_k, recall_at_k

QRELS = {"d1": 1, "d2": 1}


def test_recall():
    assert recall_at_k(["d1", "x", "d2"], QRELS, k=2) == 0.5
    assert recall_at_k(["d1", "x", "d2"], QRELS, k=3) == 1.0


def test_mrr():
    assert mrr_at_k(["x", "d2"], QRELS, k=10) == 0.5
    assert mrr_at_k(["x", "y"], QRELS, k=10) == 0.0


def test_ndcg_perfect_and_worse():
    assert ndcg_at_k(["d1", "d2", "x"], QRELS, k=10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "d1", "d2"], QRELS, k=10) < 1.0


def test_no_relevant_docs():
    assert recall_at_k(["a"], {}, k=10) == 0.0
    assert ndcg_at_k(["a"], {"a": 0}, k=10) == 0.0


def test_evaluate_skips_unjudged_queries():
    run = {"q1": ["d1"], "q_unknown": ["zzz"]}
    res = evaluate(run, {"q1": {"d1": 1}}, k=10)
    assert res["mrr@10"] == 1.0
