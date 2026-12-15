"""Dense retrieval: e5 embeddings stored in Qdrant."""

import logging
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from rag.config import Settings
from rag.data import Doc

log = logging.getLogger(__name__)

UPLOAD_BATCH = 1024


class DenseIndex:
    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.model = SentenceTransformer(cfg.dense_model)
        self.model.max_seq_length = cfg.dense_max_seq_len
        if cfg.qdrant_url:
            self.client = QdrantClient(url=cfg.qdrant_url)
        else:
            self.client = QdrantClient(path=str(cfg.artifacts_dir / "qdrant"))

    # e5 was trained with these prefixes, results are noticeably worse without them
    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            ["passage: " + t for t in texts],
            batch_size=self.cfg.dense_batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            ["query: " + t for t in texts],
            batch_size=self.cfg.dense_batch_size,
            normalize_embeddings=True,
        )

    def build(self, docs: list[Doc], cache: Path | None = None) -> None:
        if cache is not None and cache.exists():
            log.info("using cached embeddings from %s", cache)
            vectors = np.load(cache)
        else:
            vectors = self.embed_docs([d.text for d in docs])
            if cache is not None:
                np.save(cache, vectors)

        name = self.cfg.collection
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
        params = models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
        self.client.create_collection(name, vectors_config=params)
        for start in range(0, len(docs), UPLOAD_BATCH):
            batch = docs[start : start + UPLOAD_BATCH]
            self.client.upsert(
                name,
                points=[
                    models.PointStruct(
                        id=start + i, vector=vectors[start + i].tolist(), payload={"doc_id": d.id}
                    )
                    for i, d in enumerate(batch)
                ],
            )
        log.info("indexed %d docs into %s", len(docs), name)

    def search(self, queries: list[str], k: int) -> list[list[tuple[str, float]]]:
        vectors = self.embed_queries(queries)
        out = []
        for v in vectors:
            res = self.client.query_points(
                self.cfg.collection, query=v.tolist(), limit=k, with_payload=True
            ).points
            out.append([(p.payload["doc_id"], p.score) for p in res])
        return out
