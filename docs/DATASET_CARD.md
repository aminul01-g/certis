# Dataset card — CERTIS evaluation pools

## What this is

A deterministic re-slicing of **SQuAD v2.0** (Rajpurkar, Jia & Liang, 2018) into
an open-corpus retrieval-QA evaluation with three disjoint question pools.

| Split | Questions | Answerable | Unanswerable |
|---|---|---|---|
| fit | 600 | 300 | 300 |
| calib | 900 | 449 | 451 |
| test | 900 | 449 | 451 |
| **corpus** | 20,233 unique passages | — | — |

## Provenance

* Source: `train-v2.0.json` and `dev-v2.0.json` from
  `https://rajpurkar.github.io/SQuAD-explorer/dataset/`
* Licence: **CC BY-SA 4.0**. This repository's MIT licence does not extend to
  the data; the derived pools inherit CC BY-SA 4.0.
* Retrieval corpus: the union of unique paragraphs (whitespace-normalised,
  content-addressed) from both files. Train and dev share articles; deduplication
  is by content hash, so duplicates collapse.

## Why the corpus contains the test paragraphs

Because this is *open-corpus* retrieval, not "choose between two candidate
passages". A system that cannot find the paragraph that contains the answer
should fail, and hiding the paragraph would hide that failure. No model in the
pipeline is fitted on paragraph text, so the presence of a test paragraph cannot
leak a label. The leakage risk lives in the **question** pools, and those are
strictly disjoint across fit/calib/test.

## How the questions were sampled

From the 11,873 SQuAD v2 dev questions, 2,400 are drawn with a fixed seed,
stratified by `is_impossible`, then split 25 / 37.5 / 37.5 into fit / calib /
test. The split is deterministic and its membership hashes are recorded in
`data/processed/split_manifest.json`.

## What is deliberately not here

* No questions were written by hand for this project. Every question is an
  original SQuAD annotation with its original gold answer set.
* No answer spans were edited. The correctness label uses SQuAD's own token-F1
  convention at a 0.5 threshold.
* No train-set questions are used for evaluation. `train-v2.0.json` contributes
  paragraphs only.

## Known issues inherited from SQuAD

* Annotation noise: some gold answers are incomplete or arguable; token-F1
  forgives most of it, exact match does not.
* Wikipedia bias: entities, dates and spellings reflect English Wikipedia.
* Unanswerable questions are constructed adversarially against the gold
  paragraph, which makes them easier to detect than naturally unanswerable
  questions in deployment.
* The corpus is closed and clean; real corpora have boilerplate, duplicates and
  parsing noise.

## Intended use

Evaluation of selective prediction and risk-controlled abstention for retrieval
QA. **Not** a clinical, legal or safety-critical decision dataset, and not a
benchmark for factual accuracy in the abstract.
