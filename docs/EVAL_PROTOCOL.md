# Evaluation protocol

The protocol is fixed before the numbers are seen, and the numbers are produced
by scripts that can be re-run from the repository. This document is the
pre-registration of the evaluation, with the amendments recorded at the end.

## Claim under test

> Selecting the abstention threshold with a finite-sample binomial upper bound on
> the calibration set yields a deployment error rate among committed answers that
> stays at or below the budget α with probability at least 1 − δ, and does so more
> reliably than an empirical-risk threshold on the same data.

The comparison target is not a different model. It is a different *statistical
procedure* on the same model, which is the only clean way to attribute the
effect.

## Pools

| Pool | n | Used for | Never used for |
|---|---|---|---|
| fit | 600 | confidence-model parameters | thresholds, evaluation |
| calib | 900 | threshold selection (the certificate) | model fitting, evaluation |
| test | 900 | final measurement | anything upstream |

Splits are stratified by answerability and deterministic (`split_seed=20260214`).
`data/processed/split_manifest.json` carries a SHA-1 per split.

## Metrics

* **Risk** — error rate among committed answers, where an answer is correct iff
  its token-F1 against any gold answer is ≥ 0.5.
* **Coverage** — fraction of questions committed to.
* **Selective accuracy** — 1 − risk.
* **Guarantee coverage** — across repeated calibration draws, the fraction of
  draws whose measured test risk is ≤ α. *This is the headline number.*
* **AURC** — area under the risk–coverage curve.
* **ECE / Brier / AUROC** — diagnostics of the confidence score, reported with
  the explicit caveat that they are not the guarantee.
* **Recall@k / MRR** — retrieval quality, measured separately.
* **Latency** — p50/p90/p95/p99, and CPU-seconds per query.

Intervals are Clopper–Pearson (exact) for proportions; percentile bootstrap
(2000 resamples) where a proportion is not the right object.

## The guarantee experiment

For each α ∈ {0.10, 0.20, 0.25, 0.30} and each method ∈ {certified, naive}:

1. Pool `calib ∪ test` (1,800 questions).
2. Draw 40 disjoint (900, 900) partitions with a fixed seed.
3. Run the method on the calibration half only.
4. Measure the risk on the test half.
5. Count the fraction of draws with test risk ≤ α.

Theory predicts ≥ 1 − δ = 0.90 for the certified method. The naive method has no
such guarantee and is expected to fall short; the experiment measures by how
much.

## Ablations

1. **Score ablation** — reader span probability alone, same certificate, versus
   the nine-feature stack. Isolates the value of the confidence model.
2. **Retrieval ablation** — BM25-only, dense-only, hybrid RRF: Recall@1/3/5/20
   and MRR with no reader involved. Isolates retrieval from answering.
3. **Fusion ablation** — RRF rank fusion versus either retriever alone in the
   end-to-end path is *not* run (it would require a second reader sweep); the
   retrieval ablation is reported as the evidence for fusion instead, and this
   is stated as a limitation.

## Shift

Calibrate on one answerability stratum, deploy on the other, measure the risk at
the source threshold. Then adapt on 200 labelled deployment questions and
measure again. This is a deliberate exchangeability violation: the point is that
the certificate fails, and that the failure is detectable from coverage.

## Decision rules fixed in advance

* The budgets reported are α ∈ {0.05, 0.10, 0.20, 0.25, 0.30}; δ = 0.10.
* The default operating budget for the demo is α = 0.30, the tightest budget at
  which the certificate commits to any question with this reader.
* If the certified method's guarantee coverage lands below 0.90, it is reported
  as a failed replication of the theorem, not explained away.
* No threshold is ever chosen using test data. If a bug forces a re-run, both
  runs are reported.
* Any change to the reader, the corpus or the split seed invalidates all numbers
  and requires a full re-run.

## Amendments

None. (If one is needed, it is appended here with its date and reason, and the
superseded numbers stay in the record.)
