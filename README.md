# hybrid-rag-eval

Hybrid retrieval for RAG (BM25 + dense + cross-encoder reranker) and an honest
comparison of what each stage buys you, measured on BEIR FiQA-2018.

Work in progress.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_index.py   # downloads FiQA, builds bm25 + qdrant index
```
