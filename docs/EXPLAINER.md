# CERTIS, explained without jargon

This is the document to read before you talk about this project. It answers four
questions in order: **what is it, why does it matter, how was it built, and what
will someone ask you about it.**

---

## 1. What it is, in one sentence

**CERTIS is a question-answering system that is allowed to say "I don't know",
and whose operator picks a maximum acceptable error rate in advance — with a
statistical guarantee that the system actually honours it.**

That's it. Everything else is machinery in service of that sentence.

---

## 2. The problem, as a story

A company puts an AI assistant on its support desk. It answers from the
documentation. The question everyone asks is: *"How often is it wrong?"*

The usual way to answer that:

1. Take 1,000 sample questions with known answers.
2. Tune the confidence cutoff until the error on those 1,000 looks acceptable —
   say 8%.
3. Report "8% error" on a slide.
4. Ship it.

The bug is in step 2 and step 3 using **the same 1,000 questions**. The cutoff
was *chosen* because it made that particular sample look good. Measured on new
questions, the number drifts up — and nobody knows by how much, because no
error bar was ever computed.

This project measured the size of that gap on identical data and an identical
model. Only the *procedure* for choosing the cutoff differed:

| how the cutoff was chosen | kept its promise |
|---|---|
| tuned until the sample error looked small ("naive") | **35–65%** of the time |
| chosen with a finite-sample bound ("CERTIS") | **95–100%** of the time |

That table is the whole project. The rest is making it real, measurable, and
runnable.

---

## 3. The three dials (this is the mental model)

| dial | name | meaning | who sets it |
|---|---|---|---|
| **α** (alpha) | risk budget | "of the answers you give me, at most α may be wrong" | the person who owns the consequence of a wrong answer |
| **δ** (delta) | confidence | "I want that promise to hold 1 − δ of the time" | the engineer / risk owner |
| **λ** (lambda) | threshold | the confidence cutoff that makes the promise true | **the computer**, from calibration data |

You set α and δ. The machine computes λ. **Coverage** — what fraction of
questions it dares to answer — is not a dial. It is the *result*, and it is
whatever your model's accuracy can support.

That last point is the part people find surprising, and it is the honest core:
you cannot demand both a low error rate and high coverage. You can only find out
what your system is worth.

---

## 4. The promise, stated like a human

> "Pick a budget. I will choose the cutoff using data you promise me the test set
> never touched. Do that procedure tomorrow with a fresh sample, and in at least
> 9 out of 10 such runs, the answers I commit to will be wrong no more than the
> budget allows."

Note what it does **not** say: it does not say "this particular answer is 95%
likely correct". It is a promise about a *procedure* and a *set of answers*, not
about one answer. Getting this distinction right is most of the intellectual
content.

### The arithmetic, with real numbers

Take 60 calibration answers at some cutoff; 3 are wrong. Naive reading: 5% error.
The question the method asks instead: *given 3 failures in 60 trials, how high
could the true error rate plausibly be?*

| calculation | result |
|---|---|
| naive estimate 3 / 60 | 0.050 |
| Clopper–Pearson upper bound at 90% confidence | 0.108 |
| same, corrected for testing 20 candidate cutoffs (Bonferroni: δ/20) | **0.171** |

So a cutoff with "5% error" on paper only certifies **17.1%** once you account for
sampling noise and for the fact that you tried 20 cutoffs. If the budget was 5%,
this cutoff is rejected and you move to a stricter one.

This is why a low budget ends up answering nothing — the bound is honest about how
little 60 samples can prove. With 900 calibration answers the same 5% empirical
error certifies at 7.2%, which is why calibration-set size is a real cost lever.

---

## 5. How it was built (the actual sequence)

Roughly one working session, in this order. Timings are from this machine.

**Step 0 — prove the environment can do it.** Python 3.12 (via `uv`; the system
Python 3.14 had no wheels for the stack), CPU-only torch, and a check that
PyTorch/sentence-transformers actually install and run here. No GPU was
available or needed.

**Step 1 — write the protocol before looking at results.**
`docs/EVAL_PROTOCOL.md`: what counts as correct, what will be measured, what
would count as failure. This is deliberate. If you choose the metric after seeing
the numbers, you have built a demo, not evidence.

**Step 2 — build the data.** Downloaded SQuAD v2 (140k question–answer pairs over
Wikipedia). Kept the **20,233 unique paragraphs** as a search corpus, and threw
away the "here is the paragraph that contains the answer" hint — so the system
has to *find* the passage among 20,233, which is the realistic task.

Then drew 2,400 questions from the dev set and split them, by answerability, into
three pools that never mix:

| pool | n | used for | never used for |
|---|---|---|---|
| fit | 600 | training the confidence model | choosing the cutoff |
| calib | 900 | choosing the cutoff (the certificate) | training, evaluation |
| test | 900 | the final measurement, once | anything upstream |

Each split's membership is hashed into `data/processed/split_manifest.json`, so a
later run can't quietly re-split and invalidate a published number.

**Step 3 — build search.** Two retrievers that fail differently: BM25 (matches
exact words) and a small neural embedding model (matches meaning). Their rankings
are merged by reciprocal-rank fusion. Measured: the right passage is in the top 3
for 80% of answerable questions. Stored as a 69 MB index artifact.

**Step 4 — pick an answerer.** `roberta-base-squad2`, a 125M-parameter model that
points at a span of text and also has a "no answer here" output. Deliberately
CPU-sized: the point is the decision layer, and a guarantee you can only afford on
a GPU isn't a deployment guarantee.

**Step 5 — run the expensive pass exactly once.** 2,400 questions × 3 passages =
7,200 model calls (~35 minutes on 12 CPU cores). Every result is cached to JSONL
with the features and whether the answer was correct. **Nothing downstream ever
re-runs the model.** That is why changing the statistics takes seconds instead of
an hour, and why a reviewer can audit every number without a GPU.

**Step 6 — learn what "confident" means.** A logistic regression over 11
answer-free signals: the reader's span probability, its no-answer probability, how
strong and how separated the retrieval scores are, whether two retrieved passages
produced the same answer, whether the answer is just a copy of question words, and
a cross-encoder relevance score. Trained on **fit only** — 600 questions.

**Step 7 — certify a cutoff.** On **calib only** — 900 questions. For each of ~20
candidate cutoffs, compute the bound from §4 and keep the most permissive one whose
bound is under the chosen α. Bonferroni divides δ across the 20 candidates so the
*selection* is valid, not just one test.

**Step 8 — measure once on test.** Risk, coverage, confidence intervals; plus the
headline experiment (§6), the baselines, two ablations, a distribution-shift
failure case, subgroup risk, latency and cost.

**Step 9 — serve it.** FastAPI with a real UI, `/metrics` for Prometheus,
per-request ids in structured logs, rate limiting, and model warm-up behind the
readiness probe so the first user request isn't a 13-second cold start.

**Step 10 — make it checkable.** 125 offline tests (the guarantee itself is tested
on synthetic data where the true answer is known), strict type checking, linting,
CI, and a gate (`scripts/verify_results.py`) that fails the build if the report and
the numbers disagree.

**Step 11 — deploy without lying.** The hosted page is a **static replay** of the
900 held-out decisions: no model runs in the browser, and the page says so. The
real service is the container in the repo.

### Two things I got wrong, and what happened

* I claimed the cross-encoder reached "5% error in its top decile". It came from a
  400-question calibration subset; on the test pool it measures **35.6%**. I
  deleted the claim and replaced it with the honest ablation: the feature buys
  ~5 points of *certified coverage* inside the stack (24.9% → 19.7% when removed at
  α = 0.25), not magical purity.
* An unanchored `data/` rule in `.gitignore` silently excluded the source package
  `src/certis/data/`, so the first CI run failed to import it. The CI gate caught
  it in 39 seconds — which is exactly what it is for.

---

## 6. What the numbers say

**The guarantee experiment** (40 independent calibration/test draws; δ = 0.10):

| budget α | CERTIS kept promise | naive kept promise |
|---|---|---|
| 0.10 | 100% | 65% |
| 0.20 | 95% | 35% |
| 0.25 | 100% | 43% |
| 0.30 | 100% | 50% |

**The operating points** on the untouched test pool:

| α | answered | error among answered |
|---|---|---|
| 0.05 / 0.10 / 0.20 | **0%** — no cutoff is certifiable | — |
| 0.25 | 24.9% | 16.1% [11.5, 21.6] |
| 0.30 | 33.9% | 21.3% [16.9, 26.3] |

**The uncomfortable finding**: with a 125M-parameter CPU reader, you cannot
certify a 5–20% error rate at all. Saying that out loud is the point. A tuned
threshold would happily have claimed 10% and then missed it in a third of
deployments.

**Other measurements**: reader F1 0.745 / EM 0.686 on answerable questions;
confidence AUROC 0.895; 743 ms median, 897 ms p95 per question on CPU; about
**$0.021 per 1,000 questions** at an explicitly stated $0.10/CPU-hour.

**Where it breaks, measured not guessed**: calibrate on answerable questions and
deploy on unanswerable ones, and the error rate goes to 100%. The certificate was
never valid there. Also: at α = 0.30 the *overall* promise holds while answerable
questions run at 6.6% error and unanswerable ones at 100% — a marginal guarantee
can hide a terrible subgroup. Fixing that needs Mondrian calibration; this project
measures the problem and does not claim the fix.

---

## 7. Why it matters, and where the impact actually lands

The impact is **not** "better answers". The reader is ordinary. The impact is
that a team can state an error budget and *prove* it, and can see the price of
that proof in coverage.

Where that matters:

1. **Support and internal search.** A wrong policy answer costs money; "I don't
   know, here's the passage, escalate" costs a minute. Being able to promise
   "≤ 10% of answers are wrong, 9 times in 10" turns a pilot into a procurement
   decision.
2. **Regulated domains** — clinical triage, insurance, banking — where someone has
   to sign a document saying the system's error is bounded. "The vendor says 95%
   accuracy" is not signable. "Risk ≤ α at confidence 1 − δ, on a held-out pool,
   reproducible from a script" is.
3. **LLM/agent guardrails.** The same machinery wraps any generator: score the
   answer, commit or abstain with a certificate. It is model-agnostic; only the
   score changes.
4. **Model selection with a budget instead of a leaderboard.** "Which retriever
   should we buy?" becomes "at α = 0.10, which one certifies more coverage?" — a
   decision with a confidence interval attached.

And the transferable lesson for a hiring manager: *the same statistical
machinery certifies any deployed decision system*. That is why the architecture
separates "produces an answer" from "is allowed to commit it" — the second part is
reusable, and it is the part most teams get wrong.

---

## 8. If someone asks you… (answers you can give cold)

**"What did you build?"**
A retrieval-QA service whose abstention threshold is chosen with a finite-sample
guarantee, so the error rate among answers it commits to is bounded by a budget the
operator sets in advance. Plus the evaluation apparatus that proves the bound
holds, and the negative result that a base-sized CPU reader cannot certify a 5–20%
error rate.

**"Isn't this just thresholding?"**
Thresholding is *how* it answers. The contribution is *how the threshold is
chosen*: a Clopper–Pearson upper bound on a calibration set disjoint from test,
with Bonferroni over the candidate thresholds. That changes the promise from "looks
fine on my validation set" to "holds with probability 1 − δ". Same model, same
data, 95–100% vs 35–65%.

**"Why not just calibrate the probabilities?"**
Calibration bounds the error of the *score* over everything. This bounds the error
*conditional on being committed* — a different quantity — and it is the one that
matters when you're deciding whether to speak.

**"Why does it abstain so much?"**
Because a bound needs evidence. To certify α = 0.05 you need a region with almost
no observed errors and enough samples to rule out bad luck. A 900-question
calibration pool with a 125M reader can't do that, so it refuses. Coverage is a
measurement of model quality, not a tuning knob.

**"Is 30% error acceptable?"**
Not for most products — and that's the finding, not a defence. The deliverable is
the mechanism plus an honest measurement of what this reader supports. Swapping in
a stronger reader raises certified coverage; the certificate doesn't change.

**"How do I know your numbers are real?"**
`results/metrics.json` is generated by `scripts/evaluate.py` from cached
predictions; `scripts/verify_results.py` fails CI if the report disagrees with the
numbers; splits are seeded and hashed; the protocol was written before the run.
Re-run it: `make data index predict calibrate evaluate`.

**"What's the hardest part?"**
Not the ML. It's multiplicity: testing 20 cutoffs and picking the best invalidates
each individual test, so you pay a correction that visibly costs coverage. And
keeping three pools genuinely separate while iterating — which is why the pipeline
caches features so the test set is touched exactly once.

**"What would you do differently?"**
Mondrian (group-conditional) calibration first — the subgroup table shows the
marginal guarantee can hide a bad subgroup. Then a stronger reader, because
accuracy is what buys coverage at a fixed budget.

---

## 9. The 60-second version

> I built a retrieval QA system that decides whether to answer at all. The
> interesting part isn't the model — it's the decision. Instead of tuning a
> confidence cutoff until the validation error looks small, it picks the cutoff
> using an exact binomial upper confidence bound on a calibration set that is
> disjoint from the test set, with a correction for trying many cutoffs. That
> turns "about 8% error" into "error ≤ α with probability 1 − δ".
>
> I evaluated it the way that claim deserves: three disjoint pools, 40 repeated
> calibration draws, and the naive thresholding method as the control. The
> certificate held in 95–100% of draws; naive thresholding held in 35–65%. The
> honest cost is coverage: with a 125M CPU reader, at a 5–20% budget it can't
> certify anything and answers nothing; at 30% it commits to a third of questions
> at 21% error. That's the finding I report — a certificate tells you when your
> model isn't good enough.

---

## 10. Map: which file answers which question

| Question | File |
|---|---|
| What does it claim, and how is the guarantee computed? | `src/certis/risk_control.py` |
| Why is the evaluation trustworthy? | `docs/EVAL_PROTOCOL.md`, `docs/REPRODUCIBILITY.md` |
| What were the decisions and trade-offs? | `docs/CASE_STUDY.md`, `docs/ARCHITECTURE.md` |
| What are the numbers? | `results/RESULTS.md`, `results/metrics.json` |
| Where does it fail? | `docs/LIMITATIONS.md` (ten threats to validity) |
| What exactly is the model? | `docs/MODEL_CARD.md` |
| How is it served? | `src/certis/api/main.py`, `Dockerfile` |
| How do I prove it works? | `tests/` (125 offline tests), `scripts/verify_results.py` |
