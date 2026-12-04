"""Build the persisted hybrid index (BM25 + dense embeddings) over the corpus."""

from __future__ import annotations

import argparse
import json

from certis.config import settings
from certis.logging import get_logger
from certis.retrieval.hybrid import build_index
from certis.types import Passage

log = get_logger("certis.scripts.build_index")


def load_corpus(path):
    passages = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            passages.append(Passage(pid=row["pid"], title=row["title"], text=row["text"]))
    return passages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--embedding-model", default=None)
    args = parser.parse_args()

    meta = settings.index_dir / "meta.json"
    if meta.exists() and not args.force:
        log.info("build_index.skip", reason="index exists", hint="pass --force to rebuild")
        return 0

    corpus = load_corpus(settings.data_dir / "processed" / "corpus.jsonl")
    log.info("build_index.corpus", n=len(corpus))
    index = build_index(corpus, embedding_model=args.embedding_model)
    index.save(settings.index_dir)
    print(json.dumps({"passages": len(index), "path": str(settings.index_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
