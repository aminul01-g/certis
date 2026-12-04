# CERTIS — answers with an error budget

**A retrieval-QA service that abstains instead of guessing, with a finite-sample
guarantee on the error rate of the answers it does commit to.**

Ask a question. The system either answers with the evidence passage, or it
declines. Which of those two happens is decided by a statistical certificate:
*the error rate among committed answers is at most α, with probability at least
1 − δ* — where α is the risk budget the operator chose before seeing any test
data.

[![CI](https://github.com/aminul01-g/certis/actions/workflows/ci.yml/badge.svg)](https://github.com/aminul01-g/certis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**[Open the demo →](https://aminul01-g.github.io/certis/)** — a replay of the 900
held-out decisions with a risk-budget slider. It is a static page on purpose: no
model runs in your browser, and the label says so. To run the real service,
`make serve` or `docker run` (below).

---

## The result, stated precisely

The headline is not an accuracy number. It is this: **across 40 independent
calibration draws, the certified threshold kept the promise; the tuned threshold
did not.**

| method | α = 0.10 | α = 0.20 | α = 0.25 | α = 0.30 |
|---|---|---|---|---|
| **CERTIS** (certified) | **1.00** | **0.95** | **1.00** | **1.00** |
| naive empirical threshold | 0.65 | 0.35 | 0.43 | 0.50 |

*Guarantee coverage: fraction of 40 disjoint calibration/test partitions whose
measured test risk stayed within the budget. Theory requires ≥ 1 − δ = 0.90
(δ = 0.10, n = 900 per draw, Clopper–Pearson 95% intervals in
[`results/RESULTS.md`](results/RESULTS.md)).*

Two things make that table honest rather than flattering:

1. **The certified method sometimes answers nothing.** At α = 0.10 it abstained on
   all 900 test questions in every draw — a vacuously satisfied constraint, and
   the reason its guarantee coverage is 1.00. The coverage column is always
   reported next to the guarantee, never instead of it.
2. **At α = 0.30 the certificate holds with zero abstain-all draws** and commits
   to 33.9% of questions at a measured 21.3% error rate. That is the operating
   point where the system is actually useful, and the budget it can honestly
   offer with a 125M-parameter CPU reader.

## Certified operating points (held-out test pool, n = 900)

| budget α | threshold | test risk [95% CI] | coverage | answered | selective accuracy |
|---|---|---|---|---|---|
| 0.05 | — | *no threshold certifiable* | 0.0% | 0 | — |
| 0.10 | — | *no threshold certifiable* | 0.0% | 0 | — |
| 0.20 | — | *no threshold certifiable* | 0.0% | 0 | — |
| 0.25 | 0.747 | 0.161 [0.115, 0.216] | 24.9% | 224 | 83.9% |
| **0.30** | 0.646 | **0.213** [0.169, 0.263] | **33.9%** | 305 | 78.7% |

**The honest headline: a base-sized reader on open-corpus SQuAD cannot certify a
5–20% error rate.** It would take a better reader or a much larger calibration
pool. A system that tunes a threshold until validation error looks small will
report α = 0.10 anyway — and then miss that target in half its deployments.
That gap is what this project exists to measure.

## What it does

```
question ──▶ hybrid retrieval ──▶ reader (3 passages) ──▶ 11 features ──▶ confidence
              BM25 + dense          roberta-base-squad2                  │
              RRF, k=60                                                   ▼
                                                         score ≥ λ(α)? ──▶ answer + evidence
                                                                     └──▶ abstain + reason
```

| | |
|---|---|
| **Task** | Extractive QA over 20,233 SQuAD v2 passages (open corpus, gold passage not given) |
| **Reader quality** | F1 0.745 / EM 0.686 on answerable questions |
| **Retrieval** | Recall@3 0.801, MRR 0.708 (hybrid RRF) |
| **Confidence** | AUROC 0.895, ECE 0.020, AURC 0.346 |
| **Latency** | p50 743 ms, p95 897 ms on CPU (12 cores, no GPU) |
| **Cost** | 0.208 CPU-hours per 1,000 questions → **$0.021 / 1k** at an assumed $0.10/CPU-h |
| **Tests** | 125 unit tests, offline, no model download, 80% line coverage |

## Why not just calibrate the confidence?

Because a calibrated probability bounds the *marginal* error rate of the score,
not the error rate **conditional on being committed**, and it says nothing about
finite samples. [`scripts/evaluate.py`](scripts/evaluate.py) measures the gap
directly: a hard 0.5 cutoff commits 41.2% of questions at 24.5% risk while a
0.10 budget was promised, in every single draw.

## How the certificate works

1. **Split once, by purpose.** 600 questions fit the confidence stack; 900
   disjoint questions select the threshold; 900 disjoint questions are measured
   once. Membership hashes are committed in
   [`data/processed/split_manifest.json`](data/processed/split_manifest.json).
2. **Bound, don't guess.** For a candidate threshold λ, let *k* of *n* committed
   calibration answers be wrong. The certificate is the Clopper–Pearson upper
   limit `U(k, n, δ/|grid|)` — the smallest *p* whose binomial tail leaves at
   most δ/|grid| mass.
3. **Correct for selection.** Testing ~20 thresholds at level δ would inflate the
   family-wise error; the Bonferroni correction keeps the guarantee at δ for the
   *selection*, not just for one test.
4. **Serve, don't re-tune.** The API loads λ and applies it. Nothing is fitted at
   request time.

The method is Learn-then-Test (Angelopoulos et al., 2021) instantiated with an
exact binomial bound; the evaluation protocol was fixed in
[`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) before the numbers were seen.

## Ablations and failure analysis

**Score ablation, in both directions.** Against the reader's own span
probability the eleven-feature stack is *not* a better ranker across the curve —
AURC 0.346 (stack) vs 0.332 (reader probability) — and at α = 0.30 the reader
probability commits more (36.2%) at a higher realised error (22.7%). At the
tighter budget the stack commits more (24.9% at 16.1%) than the reader
probability (14.7% at 10.6%). The two are not separated by 900 questions.

What *does* pay for itself is the cross-encoder. Refitting the same model
without its two features and re-certifying gives:

| confidence model | features | AUROC | AURC | coverage @ α=0.25 | coverage @ α=0.30 |
|---|---|---|---|---|---|
| with cross-encoder | 11 | 0.895 | 0.346 | **24.9%** (risk 16.1%) | **33.9%** (risk 21.3%) |
| without | 9 | 0.889 | 0.351 | 19.7% (risk 16.4%) | 29.2% (risk 18.6%) |

So the feature buys ~5 points of certified coverage at both budgets — and only
inside the stack: as a standalone ranker it is weak (AUROC 0.715). That is the
claim the report makes; the earlier "5% error in its top decile" reading did not
survive being recomputed on the test pool, and it is gone.

**Retrieval ablation** (400 test questions, no reader):

| retriever | Recall@1 | Recall@3 | Recall@5 | Recall@20 | MRR |
|---|---|---|---|---|---|
| BM25 | **0.728** | **0.825** | 0.868 | 0.917 | **0.788** |
| dense (MiniLM-L6) | 0.552 | 0.738 | 0.772 | 0.875 | 0.654 |
| hybrid RRF | 0.668 | 0.815 | **0.878** | **0.955** | 0.759 |

RRF trades top-1 precision for tail recall — the expected shape, reported as
measured rather than as hoped. At top-3 the two are within noise on 400
questions; at top-20 fusion wins by 4 points.

**Where it breaks.** Calibrate on answerable questions and deploy on unanswerable
ones and the measured risk goes to 1.000 at 75.7% coverage. The certificate was
never valid there, and the system's own abstention rate is the observable symptom
([`results/metrics.json → shift`](results/metrics.json)).

**Subgroups at α = 0.30** (reported, *not* guaranteed — the guarantee is
marginal): answerable questions, 57.2% coverage at 6.6% risk; unanswerable
questions, 10.6% coverage at 100% risk. A group-conditional guarantee needs
Mondrian calibration, which this project lists as future work rather than
claiming.

## Live demo, and what it actually is

The hosted page at **https://aminul01-g.github.io/certis/** is a **static replay**:
it loads the recorded answer, confidence, evidence and correctness for 900
questions the system never trained on, then recomputes coverage and realised
error in the browser when you move the risk budget, using the certified
thresholds the API serves. You can see the system abstain, and you can see it be
wrong inside the budget — both are part of the argument.

The live service (model inference, `/metrics`, rate limiting) is the FastAPI app
in this repository:

```bash
make serve                                   # local
docker build -t certis . && docker run -p 7860:7860 certis   # container
```

The container is CPU-only and pre-downloads ~700 MB of model weights at build
time so the first request is not a download. Hosting it publicly at a lasting
address needs a paid container host (Hugging Face Docker Spaces now require a PRO
plan); the workflow in `.github/workflows/deploy-space.yml` deploys there when a
token and a plan exist.

## Quick start

```bash
git clone https://github.com/aminul01-g/certis && cd certis
make install                 # uv sync, Python 3.12
make data index              # download SQuAD v2, build the 20k-passage index (~7 min)
make predict calibrate       # run the reader over 2,400 questions (~32 min on 12 cores)
make evaluate                # certify, measure, write results/RESULTS.md
make serve                   # http://localhost:8000
```

Already have `artifacts/` and `results/`? Skip straight to `make serve`.

```bash
curl -s localhost:8000/v1/answer -H 'content-type: application/json' \
  -d '{"question":"Who developed the theory of general relativity?","alpha":0.3}'
```

## Reproducing the numbers

Every figure in this README comes from `results/metrics.json`, written by
`scripts/evaluate.py` from cached per-question predictions. Changing the
confidence model or the risk-control method never re-runs the reader:

```bash
make predict      # once: reader sweep -> artifacts/pools/*.jsonl
make calibrate    # fit confidence, certify thresholds
make evaluate     # risk, coverage, guarantee experiment, shift, latency
python scripts/verify_results.py   # CI gate: is the report self-consistent?
```

The configuration that produced the committed results is
[`configs/experiment.yaml`](configs/experiment.yaml). Seeds are fixed, splits are
hashed, and `scripts/verify_results.py` fails CI if the report and the numbers
disagree.

## API and observability

| Endpoint | Purpose |
|---|---|
| `POST /v1/answer` | answer or abstain, with evidence, confidence, threshold |
| `GET /v1/risk-budgets` | the certified thresholds per α |
| `GET /v1/curve` | risk–coverage frontier and operating points (drives the demo chart) |
| `GET /v1/stats` | the headline evaluation, machine-readable |
| `GET /healthz` `/readyz` | liveness and readiness (the model warms up behind readiness) |
| `GET /metrics` | Prometheus: requests by outcome, abstentions by reason, latency histogram, in-flight |

Structured JSON logs carry a `request_id` that is echoed in `x-request-id` and in
`server-timing`. Rate limiting is per client with `Retry-After`. Unhandled errors
return a sanitised envelope — never a stack trace or a filesystem path.

## Repository layout

```
src/certis/
  data/squad.py          corpus construction, disjoint stratified splits
  retrieval/hybrid.py    BM25 + dense + RRF, persisted index
  reader/extractive.py   span extraction with span/null scores
  reader/reranker.py     cross-encoder relevance feature
  confidence.py          11 answer-free features -> P(correct)
  risk_control.py        certificates, baselines, CIs, curves
  pipeline.py            batching, decision, latency accounting
  eval/                  metrics, runner, analysis
  api/                   FastAPI service, schemas, metrics, demo UI
scripts/                 one script per reported result
tests/                   125 offline tests (guarantee, metrics, API, splits)
docs/                    architecture, protocol, case study, model/dataset cards, limitations
results/                 metrics.json, RESULTS.md, retrieval ablation
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/EXPLAINER.md`](docs/EXPLAINER.md) | the whole project in plain language: what it is, how it was built, what to say when asked |
| [`docs/CASE_STUDY.md`](docs/CASE_STUDY.md) | problem, decisions, what failed, what it cost |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | data flow, module boundaries, failure behaviour |
| [`docs/EVAL_PROTOCOL.md`](docs/EVAL_PROTOCOL.md) | pre-registered evaluation protocol |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | ten threats to validity, stated plainly |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | components, licences, out-of-scope use |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) | pools, provenance, inherited SQuAD issues |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | what is deterministic, what is not, and how to check |
| [`results/RESULTS.md`](results/RESULTS.md) | the generated tables |

## What this is not

Not a chatbot, not a generative RAG system, not a claim that 30% error is
acceptable. It is a reference implementation of *risk-controlled abstention* with
the evaluation apparatus that makes the claim checkable — including the part
where the answer is "your reader is not good enough for the budget you asked
for".

## Licence

MIT for code. SQuAD v2 is CC BY-SA 4.0; derived results are CC BY 4.0.
