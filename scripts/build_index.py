import argparse
import logging
import time

from rag.bm25 import BM25Index
from rag.config import settings
from rag.data import load_fiqa
from rag.dense import DenseIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_index")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-dense", action="store_true")
    args = p.parse_args()

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    data = load_fiqa(settings.data_dir)
    log.info("corpus: %d docs, %d test queries", len(data.corpus), len(data.queries))

    t = time.perf_counter()
    BM25Index.build(data.corpus).save(settings.artifacts_dir / "bm25")
    log.info("bm25 done in %.1fs", time.perf_counter() - t)

    if args.skip_dense:
        return
    t = time.perf_counter()
    dense = DenseIndex(settings)
    dense.build(data.corpus, cache=settings.artifacts_dir / "doc_vectors.npy")
    log.info("dense done in %.1fs", time.perf_counter() - t)


if __name__ == "__main__":
    main()
