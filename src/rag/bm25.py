import logging
from pathlib import Path

import bm25s
import Stemmer

from rag.data import Doc

log = logging.getLogger(__name__)

_stemmer = Stemmer.Stemmer("english")


class BM25Index:
    def __init__(self, retriever: bm25s.BM25, doc_ids: list[str]):
        self.retriever = retriever
        self.doc_ids = doc_ids

    @classmethod
    def build(cls, docs: list[Doc]) -> "BM25Index":
        tokens = bm25s.tokenize([d.text for d in docs], stopwords="en", stemmer=_stemmer)
        retriever = bm25s.BM25()
        retriever.index(tokens)
        return cls(retriever, [d.id for d in docs])

    def save(self, path: Path) -> None:
        self.retriever.save(path, corpus=[{"id": i} for i in self.doc_ids])

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        retriever = bm25s.BM25.load(path, load_corpus=True)
        doc_ids = [row["id"] for row in retriever.corpus]
        # with a corpus attached retrieve() returns the stored dicts instead of indices
        retriever.corpus = None
        return cls(retriever, doc_ids)

    def search(self, queries: list[str], k: int) -> list[list[tuple[str, float]]]:
        tokens = bm25s.tokenize(queries, stopwords="en", stemmer=_stemmer, show_progress=False)
        idx, scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        out = []
        for row_idx, row_scores in zip(idx, scores, strict=True):
            hits = [
                (self.doc_ids[int(i)], float(s))
                for i, s in zip(row_idx, row_scores, strict=True)
                if s > 0
            ]
            out.append(hits)
        return out
