# Model card — CERTIS answering stack

This card covers the model *system* served by `/v1/answer`, not a single network.

## Components

| Component | Identity | Params | Licence | Role |
|---|---|---|---|---|
| Retriever (lexical) | BM25-Okapi over 20,233 tokenised paragraphs | — | Apache-2.0 (`rank_bm25`) | exact-term recall |
| Retriever (dense) | `sentence-transformers/all-MiniLM-L6-v2` | 22.7M | Apache-2.0 | semantic recall |
| Fusion | reciprocal rank fusion, k = 60 | 0 | — | rank-level combination |
| Reader | `deepset/roberta-base-squad2` | 125M | MIT | extractive span + no-answer score |
| Confidence | standardised logistic regression on 9 features | 19 | — | P(correct) ordering |
| Decision | Clopper–Pearson threshold selection | 0 | — | commit or abstain |

## What it is trained on, and what was trained here

* Retriever and reader are **pre-trained, not fine-tuned**. No gradient step is
  taken in this repository.
* The only fitted component is the confidence model (fit pool, 600 questions).
* Thresholds are *selected*, not trained, on a disjoint 900-question pool.

## Inputs and outputs

* Input: a single English question, 2–500 characters, whitespace-normalised.
* Output: either a committed answer span with its evidence passage and a
  confidence in [0, 1], or an abstention with a stated reason
  (`below_threshold` / `no_answer`) and the uncommitted candidate span.

## Metrics (held-out test pool, n = 900)

See `results/metrics.json` for the machine-readable record and
`results/RESULTS.md` for the tables. The headline objects are the certified
risk/coverage pairs at each α and the guarantee-coverage experiment, not a
single accuracy number.

## Intended use

Demonstration and evaluation of **selective answering with a certified error
budget**. Suitable for: research on abstention, calibration and risk control;
a reference implementation of the method.

## Out of scope

* Clinical, legal, financial or safety-critical advice.
* Multi-hop, numerical or aggregation questions.
* Non-English questions.
* Questions about documents outside the indexed corpus (it will abstain, but it
  cannot tell you the corpus is missing — only that it cannot certify an answer).

## Ethical and operational notes

* The corpus is Wikipedia-derived and inherits its coverage and framing biases.
* Abstention is not a moral safeguard: it is a calibrated refusal to answer. A
  deployment still needs human escalation paths for the abstained set.
* The service logs question text at INFO for observability. A production
  deployment should treat question text as potentially sensitive and apply a
  retention policy; this repository does not ship one.
* Measured subgroup risk is reported (`results/metrics.json → groups`) and the
  guarantee is **not** group-conditional. Do not deploy this where a per-group
  error bound is a regulatory requirement without Mondrian calibration.
