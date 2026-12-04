# Reproducibility

Every number in the README and in `results/RESULTS.md` is produced by a script in
this repository from a fixed seed. This document states what is deterministic,
what is not, and how to check the difference.

## The chain

```
SQuAD v2.0 JSON  ──build_dataset──▶ corpus.jsonl + pools.jsonl + split_manifest.json
                                             │
                                    build_index ──▶ BM25 + MiniLM embeddings
                                             │
                                 run_predictions ──▶ pools/*.jsonl  (features + correctness)
                                             │
                                    calibrate ──▶ confidence.pkl + risk_controllers.json
                                             │
                                     evaluate ──▶ results/metrics.json + RESULTS.md
```

Each stage is idempotent and cached. Re-running a stage with `--force` rebuilds
it; without `--force` it is skipped if its output exists.

## Deterministic

| Artifact | Why it reproduces |
|---|---|
| split membership | seeded sample, stratified, hashes in `split_manifest.json` |
| corpus and passage ids | content-addressed SHA-1, sorted order |
| reader outputs | greedy decoding, no sampling, `torch.no_grad()` |
| confidence model | L-BFGS logistic regression, fixed input order |
| thresholds | closed-form scan of a quantile grid |
| every metric | arithmetic over the cached JSONL |

Two consequences worth stating plainly:

* Re-running `calibrate` on the same pools produces byte-identical thresholds.
* Re-running `evaluate` on the same pools produces an identical `metrics.json`.

`tests/` pins the parts that could silently drift: SQuAD normalisation and F1,
the binomial bound's exact values, split disjointness and determinism, the
guarantee experiment on synthetic data, and the API contract.

## Not bit-reproducible

* **Torch CPU inference** can differ in the last floating-point digit across
  thread counts and CPU generations. The reader's *string* output is stable; a
  span whose score ties within 1e-6 could flip. This has not been observed here,
  but it is the honest boundary.
* **`sentence-transformers` and `transformers` versions** can change tokenisation
  or embeddings between releases. `poetry.lock`/`uv.lock` pins them; changing the
  lock invalidates the index artifact and requires `make index --force`.
* **Timing** is a measurement of one machine. The latency table says so.

## Verifying a checkout

```bash
make install
make data index                # ~8 min, 50 MB download + 700 MB models
make predict                   # ~32 min on 12 cores; ~2 h on 4
make calibrate evaluate        # seconds
python scripts/verify_results.py
```

`verify_results.py` is the CI gate. It fails when `metrics.json` is missing a
section, when a bound is non-finite for a committed answer, when the certified
method's guarantee coverage is below 0.8 or worse than the naive baseline it is
contrasted with, or when `RESULTS.md` disagrees with `metrics.json`.

## Known traps (each has bitten this project)

1. **Fitting the confidence model on the calibration pool** inflates coverage and
   invalidates the guarantee. The three pools exist to make that mistake visible
   in review.
2. **Changing `correct_f1_threshold`** changes the label, so it changes every
   number. `configs/experiment.yaml` is the record of the value used.
3. **Editing `docs/` prose without re-running `evaluate.py`** leaves stale
   numbers. The verify script checks the machine-readable report; the prose is
   checked by hand, which is why the generated `RESULTS.md` is the source of
   truth.
4. **`min_answered=30`** stops the certificate from selecting a threshold that
   answers one question perfectly. Lowering it makes coverage look better and the
   certificate weaker; the value is in `Settings`.
