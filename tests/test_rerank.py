import numpy as np

from rag.rerank import Reranker


class FakeCrossEncoder:
    """Scores a pair by how many query words appear in the passage."""

    def predict(self, pairs, batch_size=32, show_progress_bar=False):
        return np.array(
            [sum(w in passage.split() for w in query.split()) for query, passage in pairs],
            dtype=float,
        )


def make_reranker():
    r = Reranker.__new__(Reranker)
    r.model = FakeCrossEncoder()
    r.batch_size = 8
    return r


def test_reorders_by_score():
    r = make_reranker()
    cands = [("a", "nothing here"), ("b", "tax deduction rules"), ("c", "tax only")]
    ranked = r.rerank("tax deduction", cands)
    assert [d for d, _ in ranked] == ["b", "c", "a"]


def test_top_n_and_empty():
    r = make_reranker()
    cands = [(str(i), "x") for i in range(5)]
    assert len(r.rerank("x", cands, top_n=2)) == 2
    assert r.rerank("x", []) == []
