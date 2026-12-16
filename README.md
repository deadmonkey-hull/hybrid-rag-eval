# hybrid-rag-eval

Hybrid retrieval for RAG (BM25 + dense + cross-encoder reranker) and an honest
comparison of what each stage buys you, measured on BEIR FiQA-2018.

Work in progress: retrieval and reranking are done, Ragas eval of generated answers is next.

## Results

FiQA-2018 test split, 648 queries, 57,638 passages. CPU only (4 cores, no GPU).
Rerankers rescore the top 20 of the hybrid list.

| Pipeline | Recall@10 | MRR@10 | nDCG@10 | Recall@100 | ms / query (CPU) |
|---|---|---|---|---|---|
| BM25 (bm25s) | 0.318 | 0.308 | 0.251 | 0.559 | 0.7 |
| Dense (e5-small-v2, Qdrant) | 0.449 | 0.441 | 0.372 | 0.674 | 78 |
| Hybrid (RRF, k=60) | 0.451 | 0.442 | 0.369 | 0.698 | 78 |
| Hybrid + bge-reranker-base | 0.458 | 0.449 | 0.378 | 0.698 | 3,800 |
| Hybrid + bge-reranker-v2-m3 | **0.493** | **0.522** | **0.432** | 0.698 | 9,600 |

What I take from it:

- Hybrid barely moves the top 10 on its own. BM25 is much weaker than dense on these
  questions. The gain is in Recall@100, i.e. a better candidate pool.
- The reranker is where the top of the list improves: v2-m3 gives +17% nDCG@10 and
  +18% MRR@10 over plain hybrid. The first answer a user (or an LLM) sees is right
  much more often.
- bge-reranker-base is barely worth it here, and with inputs cut to 256 tokens it was
  worse than no reranking (FiQA answers are long, the relevant part often isn't at
  the start).
- Latency on CPU is not production-ready: ~10 s per query for v2-m3 over 20
  candidates. On a GPU this is tens of milliseconds, or you rerank fewer candidates.
  The numbers are here so the trade-off is visible, not hidden.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_index.py   # downloads FiQA, builds bm25 + qdrant index (~20 min on CPU)
python scripts/run_eval.py      # writes results/retrieval.json (rerank takes hours on cpu,
                                # cached per query, safe to stop and resume; --no-rerank to skip)
```

Settings are env vars with the `RAG_` prefix, see `.env.example`.
Design notes are in [docs/decisions.md](docs/decisions.md).
