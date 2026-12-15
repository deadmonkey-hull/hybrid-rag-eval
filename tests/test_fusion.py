from rag.fusion import rrf


def test_doc_in_both_lists_wins():
    bm25 = [("a", 12.0), ("b", 9.0), ("c", 3.0)]
    dense = [("c", 0.91), ("a", 0.88), ("d", 0.80)]
    fused = [d for d, _ in rrf([bm25, dense], k=60)]
    assert fused[0] == "a"
    assert set(fused) == {"a", "b", "c", "d"}


def test_scores_are_ignored():
    # same order, wildly different scales -> same fused result
    r1 = rrf([[("x", 1000.0), ("y", 1.0)]])
    r2 = rrf([[("x", 0.2), ("y", 0.1)]])
    assert [d for d, _ in r1] == [d for d, _ in r2]


def test_top_n():
    ranking = [(str(i), 1.0) for i in range(10)]
    assert len(rrf([ranking], top_n=3)) == 3


def test_empty():
    assert rrf([[], []]) == []
