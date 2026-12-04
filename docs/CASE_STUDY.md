# Case study: shipping an answer-or-abstain system that has to prove itself

## The problem

Every team that has put a retrieval-QA system in front of users has had the same
meeting: *"how often is it wrong?"* The honest answer is a number nobody can
produce for the next question, and the dishonest answer is a demo. Prompts and
thresholds get tuned on a validation set until the error looks small, the number
is written on a slide, and the first month of production traffic quietly
violates it.

The failure is statistical, not architectural. Choosing a threshold on data and
then reporting the error on the same data is optimism by construction. The gap is
not small: in this project an empirical-risk threshold kept its own promise in
35–65% of deployments depending on the budget, while the target was 90%.

CERTIS is an attempt to make the strong version of the claim — with a
finite-sample bound — and to build the whole system around being able to check
it.

## The design decision that shapes everything

The architecture separates three questions that are usually answered by one
number:

1. **What is the answer?** — retrieval and a reader.
2. **How confident is the system?** — a small model over answer-free features.
3. **May this answer be committed?** — a threshold selected so that the error
   rate among committed answers is certified at level α.

The third question is answered by an exact binomial upper confidence bound
(Clopper–Pearson) on a calibration pool that is disjoint from both the fitting
pool and the test pool. Bonferroni over the threshold grid keeps the *selection*
valid, not merely each individual test.

Two consequences fall out immediately, and both are features:

* **The system refuses to answer when it cannot certify.** At α = 0.10 that is
  every question. A demo that shows a blank answer is more informative than one
  that fabricates a 5% error rate.
* **The certificate is expensive to buy.** Coverage at a given α is a
  measurement of how good the reader is, not of how clever the threshold is.

## What was built

| Layer | Choice | Why |
|---|---|---|
| Retrieval | BM25 + MiniLM dense, RRF fusion | no tuning set spent on score normalisation; each retriever covers the other's blind spot |
| Reader | `deepset/roberta-base-squad2`, 3 passages | SQuAD2-trained so it has a no-answer head; CPU-sized on purpose |
| Reranker | `ms-marco-MiniLM-L-6` cross-encoder | a purer selector at the top of its ranking than the reader's own probability |
| Confidence | logistic regression, 11 features | auditable coefficients, no black box in the decision path |
| Decision | Learn-then-Test with a binomial UCB | the only component allowed to say "commit" |
| Serving | FastAPI, Prometheus, structlog, rate limit | the abstention rate is the deployment's early-warning signal |

## Results

### The guarantee holds; the threshold shortcut does not

Across 40 disjoint calibration/test draws (δ = 0.10, 900 questions per draw), the
certified selection kept the budget in 95–100% of draws at every α tested. The
naive empirical-risk threshold — the standard practice — kept it in 35–65%.

The certified method's high score is partly bought with abstention: at α ≤ 0.20 it
answered nothing in 90–100% of draws. The row that matters is

> **α = 0.30: 40/40 draws within budget, 35.5% mean coverage, 0 abstain-all draws.**

### A useful operating point, honestly labelled

On the held-out test pool at α = 0.30: **33.9% coverage at 21.3% error**
(95% CI [16.9%, 26.3%]), selective accuracy 78.7%. At α = 0.25: 24.9% coverage at
16.1%.

The system is not accurate enough to certify 5–20% error with a 125M-parameter
CPU reader. That is the finding, not a bug: an oracle can only certify what its
underlying accuracy supports, and the report says so where a marketing page would
put a decimal.

### Where the confidence score earns its keep — measured by removing it

Two ablations, both run by refitting the model and re-certifying on the same
pools:

* **Against the reader's own probability**, the eleven-feature stack is not a
  better ranker across the curve (AURC 0.346 vs 0.332) and at α = 0.30 it commits
  less (33.9% vs 36.2%). On 900 questions the two are not separated.
* **Against its own reduced version**, the cross-encoder features are worth
  keeping: removing them costs 5.2 points of certified coverage at α = 0.25
  (24.9% → 19.7%) and 4.7 at α = 0.30 (33.9% → 29.2%), with AURC moving 0.346 →
  0.351. Standalone, the cross-encoder is a weak ranker (AUROC 0.715).

An earlier draft of this project claimed the cross-encoder reached 5% error in
the top decile of its own ranking. That reading came from a 400-question calib
subset and did not survive recomputation on the test pool (35.6%). It was
removed rather than explained.

### Subgroups break the guarantee, as expected

At α = 0.30 the guarantee is met overall, and it is not met everywhere:
answerable questions run at 57.2% coverage and 6.6% risk, unanswerable ones at
10.6% coverage and **100%** risk. A marginal guarantee can be satisfied by being
excellent on one population and terrible on another. Group-conditional
certification (Mondrian calibration) is the fix; this project measures the
problem and does not claim the fix.

### Cost

743 ms p50, 897 ms p95 per question on 12 CPU cores, no GPU. 0.208 CPU-hours per
1,000 questions → **$0.021 per 1,000 questions** at an assumed $0.10/CPU-hour.
The dollar figure is an explicit assumption, not a cloud bill, and it is labelled
as such wherever it appears.

## Engineering decisions worth defending

**The reader runs once.** The sweep writes features and correctness per question;
every statistic is recomputed from that file in seconds. This is why adding a
confidence feature takes a five-minute re-fit instead of a thirty-minute
re-inference, and why a reviewer can audit the numbers without a GPU.

**Pools are disjoint by construction, not by discipline.** `fit` fits, `calib`
certifies, `test` measures. Hashes of each split are committed, and the
evaluation script is the only thing that reads `test`.

**Abstain-all counts as satisfying the budget.** The risk constraint is vacuous
when nothing is answered, so the guarantee experiment records it as satisfied —
and reports `abstain_all_rate` next to it, so the vacuously-true rows cannot be
quoted as a win. Reading the guarantee without the coverage column is the exact
error this project is about.

**Fail loudly at the boundary.** A missing certificate file, a feature-order
mismatch in the persisted model, or a stale report fails the CI gate
(`scripts/verify_results.py`) instead of silently serving a different guarantee
than the one documented.

## What I would do next, in order

1. **Mondrian calibration** for group-conditional risk — the measured subgroup
   gap is the largest open correctness problem.
2. **A stronger reader** (or an LLM generator with span grounding) to make
   α = 0.10 feasible. The certificate needs accuracy, not cleverness.
3. **Weighted certificates under shift.** The shift experiment shows the failure;
   density-ratio weights with an honest "approximate" label are the next step,
   and the code already has a weighted selector with a Hoeffding bound.
4. **Calibration drift monitoring.** The abstention rate is already exported;
   what is missing is an alarm when it moves beyond the calibrated coverage
   interval.

## Lessons

* **A guarantee is a product decision.** Users do not experience α; they
  experience "it answered" or "it didn't". The risk budget has to be chosen by
  someone who owns the consequence of a wrong answer.
* **Multiplicity correction is where coverage goes to die.** Bonferroni over 20
  candidates costs real coverage versus 8. The grid is a modelling choice with a
  statistical price, and it belongs in the record.
* **Negative ablations are the most useful ones.** Learning that a 19-parameter
  logistic stack does not beat the reader's own probability saved a component,
  and it is more convincing than a claimed win that would not replicate.
* **The most valuable output was the refusal.** "No threshold certifiable at
  α = 0.05" is the sentence this project exists to be able to say.
