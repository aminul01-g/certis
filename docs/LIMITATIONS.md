# Limitations and threats to validity

This file is written to be uncomfortable to read. Every limitation below is one
a reviewer would find, stated first.

## 1. The guarantee is marginal, not per-question

`P(R(λ̂) ≤ α) ≥ 1 − δ` says: across repeated draws of the calibration set, the
error rate of the committed set stays under the budget. It says nothing about
*this* question. A single answer with confidence 0.42 and threshold 0.40 is not
"95% likely correct"; it is one element of a set whose aggregate error is
bounded. Interfaces that turn the guarantee into a per-answer probability
misrepresent it, and this codebase does not do that.

## 2. The guarantee is marginal over questions, not over subgroups

Exchangeability holds over the whole calibration draw. If a subgroup (short
questions, numeric answers, a pathology) has a higher base error, the aggregate
budget is met by over-performing elsewhere. `reports`/`results` measure subgroup
risk (`results/metrics.json → groups`) and show the gap; nothing certifies it.
Mondrian (group-conditional) calibration is the standard fix and is listed as
future work, not claimed.

## 3. Exchangeability is an assumption the code cannot check

Calibration and deployment must be drawn from the same distribution. The
`shift` section of the evaluation deliberately breaks that assumption (calibrate
on answerable questions, deploy on unanswerable ones) and the measured risk
exceeds α — the guarantee is *supposed* to fail there. In production, the
abstention rate is the earliest observable symptom; that is why it is exported
as a Prometheus counter and why `/v1/stats` reports the calibrated coverage.

## 4. Correctness is a token-overlap proxy, not truth

An answer is "correct" when its token-F1 against any gold answer is ≥ 0.5. This
is the SQuAD convention and it is coarse: a semantically right paraphrase can
score 0.4, and a fluent wrong answer can score 0.6 when it reuses question
words. The entire guarantee is *defined* against this label. A deployment with a
different correctness definition (exact match, entailment, human review) needs
its own labels and its own calibration; the method transfers, the numbers do
not.

## 5. Extractive-only, single-hop, closed corpus

The reader returns a span from a retrieved paragraph. It cannot compose an answer
across passages, do arithmetic, answer from parametric knowledge, or say "the
corpus does not contain this" as a committed, useful output — unanswerable
questions are simply abstentions. Adding an LLM generator would change the
confidence model's feature space and invalidate the current certificates until
recalibrated.

## 6. SQuAD is a benchmark, not a deployment distribution

Real enterprise questions are longer, noisier, more conversational, and often
answerable only from documents that are not Wikipedia paragraphs. The corpus
here is 20,233 paragraphs with a known answer span, which makes retrieval
unrealistically well-posed. Expect lower coverage on real corpora; the method
degrades gracefully (it abstains) but the coverage numbers do not transfer.

## 7. The confidence stack is deliberately small

Nine features and a logistic regression. It is interpretable and cheap, and the
ablation shows it beats the reader's own probability at matched risk. It is not
a fine-tuned verifier; a cross-encoder NLI checker would likely buy coverage.
That is a scope choice, and it means the reported coverage is a floor, not a
ceiling.

## 8. Latency figures are single-host and uncontended

Reported percentiles come from one CPU-only run, batched at 32 questions. They
are honest for that configuration and are not a throughput claim. Serving
serialises reader inference behind a semaphore, so throughput scales by adding
replicas, not by increasing concurrency on one.

## 9. The cost model is an assumption

`usd_per_1k_at_assumed_rate` multiplies measured CPU-seconds by a stated
dollar-per-CPU-hour. It is not a cloud bill. It exists so the guarantee's price
is visible: coverage is bought with abstention, and abstention has a cost only
if someone was going to answer those questions by hand.

## 10. What was not done

* No human evaluation of answer usefulness.
* No adversarial or jailbreak testing of the question encoder.
* No multi-lingual evaluation (the reader is English-only).
* No comparison against a fine-tuned reader or a generative RAG baseline — the
  baselines are thresholding strategies, which is what the claim is about.
* The dataset release is SQuAD-derived and inherits SQuAD's known annotation
  noise and Wikipedia bias.
