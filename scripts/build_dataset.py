"""Build the SQuAD-v2 corpus, question pools and split manifest.

Outputs (all under ``data/processed``):

* ``corpus.jsonl``        - unique passages, content-addressed ids
* ``questions.jsonl``     - sampled dev questions with split labels
* ``split_manifest.json`` - counts, seed, and the hash of each split

Idempotent: re-running with the same seed rewrites byte-identical files, which
the reproducibility test checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from certis.config import settings
from certis.data.squad import (
    build_corpus,
    build_examples,
    ensure_squad_files,
    example_to_dict,
    load_json,
    split_examples,
    write_jsonl,
)
from certis.logging import get_logger

log = get_logger("certis.scripts.build_dataset")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-questions", type=int, default=settings.n_dev_questions)
    parser.add_argument("--seed", type=int, default=settings.split_seed)
    parser.add_argument("--force", action="store_true", help="rebuild even if outputs exist")
    args = parser.parse_args()

    processed = settings.data_dir / "processed"
    corpus_path = processed / "corpus.jsonl"
    questions_path = processed / "questions.jsonl"
    manifest_path = processed / "split_manifest.json"
    if corpus_path.exists() and questions_path.exists() and not args.force:
        log.info("build_dataset.skip", reason="outputs exist", hint="pass --force to rebuild")
        return 0

    train_path, dev_path = ensure_squad_files()
    corpus = build_corpus(load_json(train_path), load_json(dev_path))
    examples = build_examples(load_json(dev_path))

    fractions = {
        "fit": settings.fit_fraction,
        "calib": settings.calib_fraction,
        "test": round(1.0 - settings.fit_fraction - settings.calib_fraction, 6),
    }
    splits = split_examples(examples, n_total=args.n_questions, fractions=fractions, seed=args.seed)

    processed.mkdir(parents=True, exist_ok=True)
    n_corpus = write_jsonl(
        corpus_path,
        ({"pid": p.pid, "title": p.title, "text": p.text} for p in corpus),
    )
    n_questions = write_jsonl(
        questions_path,
        (example_to_dict(ex, name) for name, items in splits.items() for ex in items),
    )

    manifest = {
        "seed": args.seed,
        "n_corpus": n_corpus,
        "n_questions": n_questions,
        "splits": {
            name: {
                "n": len(items),
                "answerable": sum(1 for e in items if e.has_answer),
                "impossible": sum(1 for e in items if e.is_impossible),
                "sha1": hashlib.sha1("\n".join(sorted(e.qid for e in items)).encode()).hexdigest(),
            }
            for name, items in splits.items()
        },
        "fractions": fractions,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    log.info("build_dataset.done", corpus=n_corpus, questions=n_questions)
    print(json.dumps(manifest["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
