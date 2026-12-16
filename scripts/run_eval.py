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
from rag.rerank import Reranker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("run_eval")

RESULTS_DIR = Path("results")

# (model, max tokens). base gets 512 because cutting fiqa answers to 256 made it
# worse than no reranking at all; v2-m3 at 384 is the speed/quality compromise on cpu
RERANKERS = [
    ("BAAI/bge-reranker-base", 512),
    (settings.reranker_model, settings.reranker_max_len),
]


def _rerank_all(model_name, max_len, qids, texts, hybrid_hits, doc_text):
    """Rerank top-N of every hybrid list. Per-query results are cached on disk so a long
    cpu run can be stopped and resumed."""
    n = settings.rerank_candidates
    cache_path = settings.artifacts_dir / f"rerank_{model_name.split('/')[-1]}_{max_len}_{n}.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            row = json.loads(line)
            cache[row["qid"]] = row
    reranker = None
    spent, done_now = 0.0, 0
    out = []
    with open(cache_path, "a") as f:
        for i, (qid, q, hits) in enumerate(zip(qids, texts, hybrid_hits, strict=True)):
            if qid not in cache:
                reranker = reranker or Reranker(model_name, max_length=max_len)
                t = time.perf_counter()
                ranked = reranker.rerank(q, [(d, doc_text[d]) for d, _ in hits[:n]])
                took = time.perf_counter() - t
                spent, done_now = spent + took, done_now + 1
                cache[qid] = {"qid": qid, "ranked": ranked, "sec": took}
                f.write(json.dumps(cache[qid]) + "\n")
                f.flush()
            if i and i % 100 == 0:
                log.info("%s: %d/%d", model_name, i, len(qids))
            # keep the tail below the rerank window so recall@100 stays comparable
            out.append([tuple(x) for x in cache[qid]["ranked"]] + hits[n:])
    per_query = sum(cache[q]["sec"] for q in qids) / len(qids)
    return out, per_query


def _ids(hits):
    return [d for d, _ in hits]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="only first N queries, for quick runs")
    p.add_argument("--no-rerank", action="store_true", help="skip the (slow on cpu) rerank stage")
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

    if not args.no_rerank:
        doc_text = {d.id: d.text for d in data.corpus}
        for model_name, max_len in RERANKERS:
            key = "rerank_" + model_name.split("/")[-1]
            hits, per_query = _rerank_all(model_name, max_len, qids, texts, hybrid_hits, doc_text)
            runs[key] = hits
            timings[key] = timings["hybrid_rrf"] + per_query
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
