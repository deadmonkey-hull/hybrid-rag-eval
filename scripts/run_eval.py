"""Run retrieval variants over FiQA test queries and write metrics to results/."""

import argparse
import json
import logging
import time
from pathlib import Path

from rag.bm25 import BM25Index
from rag.config import settings
from rag.data import load_fiqa
from rag.dense import DenseIndex
from rag.fusion import rrf
from rag.metrics import evaluate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("run_eval")

RESULTS_DIR = Path("results")


def _ids(hits):
    return [d for d, _ in hits]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="only first N queries, for quick runs")
    args = p.parse_args()

    data = load_fiqa(settings.data_dir)
    qids = list(data.queries)[: args.limit]
    texts = [data.queries[q] for q in qids]
    k = settings.top_k

    bm25 = BM25Index.load(settings.artifacts_dir / "bm25")
    dense = DenseIndex(settings)

    timings = {}
    t = time.perf_counter()
    bm25_hits = bm25.search(texts, k)
    timings["bm25"] = (time.perf_counter() - t) / len(texts)

    t = time.perf_counter()
    dense_hits = dense.search(texts, k)
    timings["dense"] = (time.perf_counter() - t) / len(texts)

    t = time.perf_counter()
    hybrid_hits = [
        rrf([b, d], k=settings.rrf_k, top_n=k) for b, d in zip(bm25_hits, dense_hits, strict=True)
    ]
    # fusion itself is ~free, so hybrid latency = bm25 + dense
    fuse_time = (time.perf_counter() - t) / len(texts)
    timings["hybrid_rrf"] = timings["bm25"] + timings["dense"] + fuse_time

    runs = {
        "bm25": bm25_hits,
        "dense": dense_hits,
        "hybrid_rrf": hybrid_hits,
    }
    results = {}
    for name, hits in runs.items():
        run = {q: _ids(h) for q, h in zip(qids, hits, strict=True)}
        metrics = evaluate(run, data.qrels, k=10)
        metrics["ms_per_query"] = round(timings[name] * 1000, 1)
        results[name] = {m: round(v, 4) for m, v in metrics.items()}
        log.info("%-12s %s", name, results[name])

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "retrieval.json"
    out.write_text(json.dumps({"n_queries": len(qids), "results": results}, indent=2))
    log.info("written %s", out)


if __name__ == "__main__":
    main()
