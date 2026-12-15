# hybrid-rag-eval

Hybrid retrieval for RAG (BM25 + dense + cross-encoder reranker) and an honest
comparison of what each stage buys you, measured on BEIR FiQA-2018.

Work in progress: retrieval baselines are done, reranker and Ragas eval are next.

## Results so far

FiQA-2018 test split, 648 queries, 57,638 passages. CPU only (4 cores).

| Retriever | Recall@10 | MRR@10 | nDCG@10 | Recall@100 | ms / query |
|---|---|---|---|---|---|
| BM25 (bm25s) | 0.318 | 0.308 | 0.251 | 0.559 | 0.7 |
| Dense (e5-small-v2, Qdrant) | 0.449 | 0.441 | 0.372 | 0.674 | 83 |
| Hybrid (RRF, k=60) | 0.451 | 0.442 | 0.369 | **0.698** | 84 |

Hybrid barely moves the top 10 here, BM25 is much weaker than dense on these
questions and pulls some noise into the head of the list. The gain is in Recall@100:
the candidate pool for a reranker gets bigger, which is the whole reason to fuse.
Dense latency is mostly query encoding plus embedded Qdrant doing brute force.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_index.py   # downloads FiQA, builds bm25 + qdrant index (~20 min on CPU)
python scripts/run_eval.py      # writes results/retrieval.json
```

Settings are env vars with the `RAG_` prefix, see `.env.example`.
Design notes are in [docs/decisions.md](docs/decisions.md).
