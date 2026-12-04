---
title: CERTIS — answers with an error budget
emoji: 🎯
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Retrieval QA that abstains, with a certified error bound
---

# CERTIS

Retrieval question answering over 20,233 SQuAD passages. The system commits an
answer only when a finite-sample certificate says the error rate among committed
answers is at most the requested budget α (with confidence 1 − δ).

* Pick a risk budget and ask a question.
* Every committed answer carries its evidence passage and confidence.
* The threshold is not tuned on test data: it comes from a Clopper–Pearson
  binomial bound on a disjoint calibration pool.

The full evaluation, ablations and limitations live in the GitHub repository.
This Space runs the same code on CPU. First request after a cold start may take
a few seconds while the reader warms up.
