# Decisions

Short log of choices and why. Newest at the bottom.

**Dataset: BEIR FiQA-2018.** Real user questions (finance Q&A), 57k answer passages,
648 test queries with relevance judgements. Close enough to support-style search, and
the qrels let me compute recall/MRR/nDCG without hand labelling.

**BM25 via bm25s, not Elasticsearch/OpenSearch.** For a 57k corpus an in-process index
is enough and keeps setup to `pip install`. English stemmer + stopwords.

**Dense model: e5-small-v2, max_seq_len 256.** I wanted e5-base, but on a 4-core CPU it
encodes ~16 docs/s (about an hour for the corpus) vs ~53 docs/s for small. 95% of FiQA
passages are under ~370 words, so 256 tokens cuts a tail of long answers; acceptable
for a first pass, revisit if recall on long docs looks bad.

**Qdrant embedded by default.** `QdrantClient(path=...)` needs no server. Set
`RAG_QDRANT_URL` and use docker-compose for the real server; code path is the same.

**Fusion: RRF (k=60).** BM25 scores and cosine similarities are on different scales,
min-max normalisation per query is noisy. RRF only uses ranks and has one parameter.

**Reranker: bge-reranker-v2-m3 over top 20, max 384 tokens.** Tried three on a 100-query
sample first: ms-marco-MiniLM-L6 (fast, ~no gain), bge-reranker-base (small gain at 512
tokens, a loss at 256) and v2-m3 (clear gain). Kept base in the table as a reference.
20 candidates and 384 tokens are a CPU budget choice, with a GPU I'd go to 50 and 512.

**Rerank results are cached per query** (`artifacts/rerank_*.jsonl`). A full CPU run of
v2-m3 is ~1h45m; the cache lets it be stopped and resumed and makes re-running the
metrics free.
