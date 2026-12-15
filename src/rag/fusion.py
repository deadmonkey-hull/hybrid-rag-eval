from collections import defaultdict


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60, top_n: int | None = None):
    """Reciprocal rank fusion.

    Each ranking is a list of (doc_id, score) sorted best first. Scores are ignored,
    only positions matter, which is the point: bm25 and cosine scores live on
    different scales and normalising them is fragile.
    """
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    result = sorted(fused.items(), key=lambda x: x[1], reverse=True)
    return result[:top_n] if top_n else result
