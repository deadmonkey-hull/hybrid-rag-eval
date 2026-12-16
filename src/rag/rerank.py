"""Cross-encoder reranking of a candidate list."""

import logging

from sentence_transformers import CrossEncoder

log = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 32):
        self.model = CrossEncoder(model_name, max_length=max_length)
        self.batch_size = batch_size

    def rerank(
        self, query: str, candidates: list[tuple[str, str]], top_n: int | None = None
    ) -> list[tuple[str, float]]:
        """candidates: (doc_id, text). Returns (doc_id, score) sorted best first."""
        if not candidates:
            return []
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        ranked = sorted(
            zip((d for d, _ in candidates), map(float, scores), strict=True),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_n] if top_n else ranked
