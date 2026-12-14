"""Load BEIR FiQA-2018 from the HF hub and cache it as plain jsonl."""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class Doc:
    id: str
    text: str


@dataclass
class FiQA:
    corpus: list[Doc]
    queries: dict[str, str]  # query id -> text, test split only
    qrels: dict[str, dict[str, int]]  # query id -> {doc id: relevance}


def _download(data_dir: Path) -> None:
    from datasets import load_dataset

    data_dir.mkdir(parents=True, exist_ok=True)
    corpus = load_dataset("BeIR/fiqa", "corpus", split="corpus")
    queries = load_dataset("BeIR/fiqa", "queries", split="queries")
    qrels = load_dataset("BeIR/fiqa-qrels", split="test")

    with open(data_dir / "corpus.jsonl", "w") as f:
        for row in corpus:
            # titles are empty in fiqa, keep only the text
            f.write(json.dumps({"id": row["_id"], "text": row["text"]}) + "\n")

    test_ids = {str(r["query-id"]) for r in qrels}
    with open(data_dir / "queries.jsonl", "w") as f:
        for row in queries:
            if row["_id"] in test_ids:
                f.write(json.dumps({"id": row["_id"], "text": row["text"]}) + "\n")

    with open(data_dir / "qrels.jsonl", "w") as f:
        for r in qrels:
            row = {"qid": str(r["query-id"]), "did": str(r["corpus-id"]), "rel": r["score"]}
            f.write(json.dumps(row) + "\n")
    log.info("saved fiqa to %s", data_dir)


def _read_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def load_fiqa(data_dir: Path) -> FiQA:
    if not (data_dir / "qrels.jsonl").exists():
        _download(data_dir)

    corpus = [Doc(r["id"], r["text"]) for r in _read_jsonl(data_dir / "corpus.jsonl")]
    queries = {r["id"]: r["text"] for r in _read_jsonl(data_dir / "queries.jsonl")}
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for r in _read_jsonl(data_dir / "qrels.jsonl"):
        qrels[r["qid"]][r["did"]] = r["rel"]
    return FiQA(corpus, queries, dict(qrels))
