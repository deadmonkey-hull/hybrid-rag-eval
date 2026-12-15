import math


def recall_at_k(retrieved: list[str], relevant: dict[str, int], k: int) -> float:
    rel = {d for d, r in relevant.items() if r > 0}
    if not rel:
        return 0.0
    return len(rel.intersection(retrieved[:k])) / len(rel)


def mrr_at_k(retrieved: list[str], relevant: dict[str, int], k: int) -> float:
    for i, doc_id in enumerate(retrieved[:k], start=1):
        if relevant.get(doc_id, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum(
        (2 ** relevant.get(d, 0) - 1) / math.log2(i + 1)
        for i, d in enumerate(retrieved[:k], start=1)
    )
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 1) for i, r in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(
    run: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int = 10
) -> dict[str, float]:
    """Average metrics over queries that have judgements."""
    qids = [q for q in run if q in qrels]
    if not qids:
        return {}
    n = len(qids)
    return {
        f"recall@{k}": sum(recall_at_k(run[q], qrels[q], k) for q in qids) / n,
        f"mrr@{k}": sum(mrr_at_k(run[q], qrels[q], k) for q in qids) / n,
        f"ndcg@{k}": sum(ndcg_at_k(run[q], qrels[q], k) for q in qids) / n,
        "recall@100": sum(recall_at_k(run[q], qrels[q], 100) for q in qids) / n,
    }
