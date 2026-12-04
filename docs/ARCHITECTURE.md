# Architecture

CERTIS is three systems stacked deliberately: a **retriever**, an **answerer**,
and a **risk controller**. Only the third one decides whether to speak. Keeping
them apart is what makes the guarantee auditable — the component that answers is
never the component that decides whether the answer is safe to commit.

```mermaid
flowchart TB
    subgraph offline["Offline: build once"]
        A[SQuAD v2 raw JSON] --> B[corpus.jsonl<br/>20,233 unique passages]
        B --> C[BM25 index]
        B --> D[dense embeddings<br/>MiniLM-L6, 384-d]
        C --> E[(hybrid index artifact)]
        D --> E
        A --> F[question pools<br/>fit / calib / test<br/>disjoint, stratified]
        F --> G[reader sweep<br/>artifacts/pools/*.jsonl]
        G --> H[confidence model<br/>fit pool]
        G --> I[certified thresholds<br/>calib pool]
        H --> J[(confidence.pkl)]
        I --> K[(risk_controllers.json)]
    end

    subgraph online["Online: per request"]
        Q[question] --> R[hybrid retrieval<br/>BM25 + dense, RRF k=60]
        R --> S[reader on top-3 passages<br/>roberta-base-squad2]
        S --> T[9 features<br/>span, null, margin, agreement, ...]
        T --> U[confidence score]
        U --> V{score ≥ λ(α)?}
        V -->|yes| W[commit answer + evidence]
        V -->|no| X[abstain, state the reason]
    end

    J -.-> U
    K -.-> V
    E -.-> R
```

## Why the threshold is not just a hyperparameter

A conventional system tunes λ on validation data until the validation error
looks acceptable. That number is optimistic by construction: the same data chose
the threshold and measured it. CERTIS instead asks a question with an answer
that can be checked — *what is the largest set of questions I can answer while
certifying that the error rate among them is at most α?* — and answers it with a
bound that holds for any sample size.

The bound is the Clopper–Pearson upper confidence limit on a Bernoulli rate.
For ``k`` wrong answers among ``n`` committed ones, the certificate is the
smallest ``p`` whose binomial tail leaves at most ``δ'`` mass, and the threshold
is the most permissive grid point whose certificate is under α. Bonferroni over
the grid keeps the *selection* valid, not just each individual test.

## Module map

| Module | Responsibility | Not responsible for |
|---|---|---|
| `certis.data.squad` | download, corpus, disjoint stratified splits | model fitting |
| `certis.retrieval.hybrid` | BM25 + dense + RRF, persistence | deciding if a passage is enough |
| `certis.reader.extractive` | span extraction, span and null scores | abstention |
| `certis.confidence` | 9 answer-free features → P(correct) | thresholds |
| `certis.risk_control` | selection, bounds, baselines, CIs | model inference |
| `certis.pipeline` | wiring, batching, latency accounting | evaluation |
| `certis.eval.analysis` | guarantees, ablations, shift, cost | inference |
| `certis.api.main` | HTTP, validation, rate limit, metrics | any modelling |

## Data flow, and where the guarantees live

1. **Corpus** — the union of unique paragraphs from SQuAD train and dev. No model
   is trained on passage text, so test paragraphs in the index cannot leak
   labels; what must be disjoint is the *question* pools, and they are.
2. **Pools** — questions are split by answerability strata into `fit` (600),
   `calib` (900) and `test` (900). Membership is written to
   `data/processed/split_manifest.json` with a hash per split, so a re-split
   cannot silently invalidate a reported number.
3. **Reader sweep** — one pass over the pools writes features *and* correctness
   per question. Everything downstream is arithmetic over that file.
4. **Certification** — the confidence model is fitted on `fit`; thresholds are
   selected on `calib`; `test` is touched once, by `scripts/evaluate.py`.
5. **Serving** — the API loads the index and the certificates and applies them.
   It cannot re-tune anything at request time.

## Latency budget (measured, CPU-only)

Retrieval is ~20 ms (BM25 over 20k passages + one 384-d query embedding and a
matrix product). The reader dominates: ~0.4–0.7 s per question for three
passages in a batch on a 12-core box. Serving is bounded by a semaphore so that
concurrency degrades queueing, not accuracy. The demo's p50/p95 are reported in
`results/metrics.json` rather than advertised here.

## Failure behaviour

* **No span found** → abstain, `reason=no_answer`.
* **Below threshold** → abstain, `reason=below_threshold`, answer still shown to
  the operator but not committed.
* **Model unavailable at boot** → `/readyz` returns 503; `/healthz` distinguishes
  `loading` from `ok`; the container healthcheck gates traffic.
* **Rate limit** → 429 with `Retry-After`; health endpoints are never limited.
* **Any unhandled exception** → sanitised JSON envelope with the request id, no
  stack trace or path leaked to the client.
