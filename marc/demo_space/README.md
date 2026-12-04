---
title: MARC decision API
colorFrom: gray
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: JSON API for Singularity-MARC-0.8B (llama.cpp, CPU)
---

# MARC decision API

Built for the White Circle Halo Competition. Serves
[Singularity-MARC-0.8B](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B) (Q8_0 GGUF, llama.cpp on
CPU) as a small JSON API.

- `POST /decide` with `{intent, natural_language_constraints, structured_constraints, max_total_budget_usd, context,
  candidates[2..10]}` returns `{decision, decision_confidence, latency_s}`. `decision` is MARC's JSON decision: single,
  workflow (a DAG of steps), abstain or clarify. `decision_confidence` is the probability the model gave its own
  decision fields.
- `GET /samples` returns demo requests from MARC-eval-unseen with their reference decisions.
- `GET /benchmarks` returns the evaluation tables (MARC-eval-unseen and typed-decisions).
- `GET /health` says when the model has loaded.

CPU inference on the free tier takes tens of seconds per request. Advisory only: it never calls, pays or signs.
