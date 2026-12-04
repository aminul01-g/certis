"""SQuAD v2 loading, corpus construction and leakage-safe splitting.

Design decisions that the evaluation depends on:

* The retrieval corpus is the set of **unique paragraphs** from both the SQuAD
  train and dev files.  Gold paragraphs of evaluation questions are therefore
  present, which makes retrieval realistic open-corpus retrieval rather than a
  "pick one of two candidate paragraphs" task.
* No model is fitted on any paragraph text, so including dev paragraphs cannot
  leak labels.  What *must* be disjoint is the **question** pools: the
  confidence model (fit), the risk-control calibration set (calib) and the test
  set are three disjoint samples of dev questions, stratified by answerability.
* Splits are deterministic given ``settings.split_seed``; membership is written
  to disk so a later run cannot silently re-split.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from certis.config import settings
from certis.logging import get_logger
from certis.types import Passage, QAExample

log = get_logger("certis.data")

SplitName = Literal["fit", "calib", "test"]


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def passage_id(context: str) -> str:
    """Content-addressed id: identical paragraphs from train and dev collide."""
    return _sha(" ".join(context.split()))[:16]


def download(url: str, dest: Path, *, timeout: int = 180) -> Path:
    """Download ``url`` to ``dest`` once. Raises ``RuntimeError`` on failure."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("download.start", url=url, dest=str(dest))
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as fh:
            while chunk := response.read(1 << 20):
                fh.write(chunk)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"failed to download {url}: {exc}") from exc
    tmp.replace(dest)
    log.info("download.done", dest=str(dest), bytes=dest.stat().st_size)
    return dest


def ensure_squad_files() -> tuple[Path, Path]:
    settings.ensure_dirs()
    train = download(settings.squad_train_url, settings.raw_data_dir / "train-v2.0.json")
    dev = download(settings.squad_dev_url, settings.raw_data_dir / "dev-v2.0.json")
    return train, dev


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def build_corpus(*datasets: dict[str, Any]) -> list[Passage]:
    """Unique paragraphs across the given SQuAD payloads, stably ordered."""
    seen: dict[str, Passage] = {}
    for payload in datasets:
        for article in payload["data"]:
            title = article.get("title", "")
            for paragraph in article["paragraphs"]:
                context = paragraph["context"]
                pid = passage_id(context)
                if pid not in seen:
                    seen[pid] = Passage(pid=pid, title=title, text=context)
    corpus = [seen[pid] for pid in sorted(seen)]
    log.info("corpus.built", passages=len(corpus))
    return corpus


def build_examples(dev: dict[str, Any]) -> list[QAExample]:
    """Flatten SQuAD v2 dev into ``QAExample`` records with gold passage ids."""
    examples: list[QAExample] = []
    for article in dev["data"]:
        title = article.get("title", "")
        for paragraph in article["paragraphs"]:
            pid = passage_id(paragraph["context"])
            for qa in paragraph["qas"]:
                answers = tuple(a["text"] for a in qa.get("answers", []) if a.get("text"))
                impossible = bool(qa.get("is_impossible", False)) or not answers
                examples.append(
                    QAExample(
                        qid=str(qa["id"]),
                        question=str(qa["question"]).strip(),
                        answers=answers,
                        is_impossible=impossible,
                        gold_pids=(pid,),
                        title=title,
                    )
                )
    log.info(
        "examples.built",
        total=len(examples),
        answerable=sum(1 for e in examples if e.has_answer),
    )
    return examples


def _allocate(total: int, fractions: dict[str, float]) -> dict[str, int]:
    """Deterministic largest-remainder allocation of ``total`` across fractions."""
    raw = {k: total * v for k, v in fractions.items()}
    base = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(base.values())
    order = sorted(raw, key=lambda k: (-(raw[k] - base[k]), k))
    for key in order[:remainder]:
        base[key] += 1
    return base


def split_examples(
    examples: list[QAExample],
    *,
    n_total: int,
    fractions: dict[SplitName, float],
    seed: int,
) -> dict[SplitName, list[QAExample]]:
    """Sample ``n_total`` questions and split them, stratified by answerability."""
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    n_total = min(n_total, len(examples))

    by_stratum: dict[bool, list[QAExample]] = defaultdict(list)
    for ex in examples:
        by_stratum[ex.is_impossible].append(ex)

    rng = random.Random(seed)
    out: dict[SplitName, list[QAExample]] = {name: [] for name in fractions}
    # Allocate n_total across strata in proportion to their size, then split
    # each stratum across fit/calib/test, so every split has both answerable
    # and unanswerable questions in roughly the corpus ratio.
    stratum_sizes = {k: len(v) for k, v in by_stratum.items()}
    total_pool = sum(stratum_sizes.values())
    for stratum, pool in sorted(by_stratum.items()):
        share = round(n_total * stratum_sizes[stratum] / total_pool)
        share = min(share, len(pool))
        shuffled = sorted(pool, key=lambda e: e.qid)
        rng.shuffle(shuffled)
        chosen = shuffled[:share]
        alloc = _allocate(len(chosen), {str(k): v for k, v in fractions.items()})
        cursor = 0
        for name in fractions:
            out[name].extend(chosen[cursor : cursor + alloc[str(name)]])
            cursor += alloc[str(name)]
    for name in out:
        out[name].sort(key=lambda e: e.qid)
    log.info("split.done", **{name: len(items) for name, items in out.items()})
    return out


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def example_to_dict(ex: QAExample, split: str) -> dict[str, Any]:
    return {
        "qid": ex.qid,
        "question": ex.question,
        "answers": list(ex.answers),
        "is_impossible": ex.is_impossible,
        "gold_pids": list(ex.gold_pids),
        "title": ex.title,
        "split": split,
    }


def example_from_dict(row: dict[str, Any]) -> QAExample:
    return QAExample(
        qid=row["qid"],
        question=row["question"],
        answers=tuple(row["answers"]),
        is_impossible=bool(row["is_impossible"]),
        gold_pids=tuple(row["gold_pids"]),
        title=row.get("title", ""),
    )
