# Singularity MARC 0.8B: limitations

Round 3 (`main`, weights `ec819b0a`). Every number here is in `EVALUATION.json` with its source.

## What it is not

- An advisory router. It does not retrieve services, verify providers, quote prices, pay, sign or call anything.
  Budgets, networks, approvals and allowlists must be enforced in code, outside the model.
- Not a general chat model. It was trained to answer one JSON request with one JSON decision.
- English only. Requests up to about 7k tokens were trained; longer requests are untested.

## Accuracy

- **Larger frontier models do better on open-ended real questions.** On 49 fresh posts asking which service to use,
  every large or frontier model we ran scores above MARC on rows fully right (0.65 to 0.90 against 0.49); on the
  decision mode MARC (0.694) ties Claude Haiku 5.5 and is above Grok 4.7 (0.673) only. Full table:
  `marc/reports/frontier/summary.md` in the code repository.
- **Its main real-world error is a false pick.** When no candidate meets the poster's limits it picks one anyway in 7 of
  20 such holdout rows, usually by assuming a capability the listing never states. Jev 1.14 makes the opposite error:
  it never false-picks but gives up on 19 of 29 asks where a service fits.
- **The headline eval is synthetic.** MARC-eval-unseen uses real catalog services and unseen brands, but its requests
  come from the same generation pipeline as the training data, and a row was kept only when a blind grader from another
  model family agreed with the label. That favours clear-cut cases: 0.932 exact match there does not carry over to real
  asks (0.490 on the fresh holdout).
- **Frontier models are close on the synthetic eval too.** On a 150-row sample of MARC-eval-unseen, Gemini 3.8 Flash
  (0.953) and Claude Sonnet 5.5 (0.940) score above MARC (0.907) on exact match, at 4 to 5 s per decision against 0.46 s.
- **Workflows.** 29 of 200 workflow rows are missed; 7 of those are valid alternatives and 22 are real mistakes.
- **Hard constraints.** 1.5% of decisions still violate a hard constraint (base model: 42.3%).
- **Small real-question sets.** One holdout row is 2 points, one single-pick row 3.6. The answer key comes from two
  labeling models that agreed, not from people.

## Calibration

- The `confidence` field the model writes copies the style of its training data and does not rank its errors (AUROC
  0.436). Use the probability of the decision tokens instead (ECE 0.023, Brier 0.044, AUROC 0.879), as
  `marc.eval_model` and the demo API do.

## Runtime

- llama.cpp is not supported yet: the converted GGUF stops on a state-shape assertion at load time (build b9430).
- Apple MPS in PyTorch takes a slow reference path for prefill (about 5 s per row); use MLX on a Mac.
- CPU inference with transformers takes over 2 minutes per decision.
- MLX 4-bit and 8-bit lose 1 to 3 exact-match points on the 100 speed rows (0.92 and 0.93 against 0.95 on GPU).
- Converting with `mlx_lm convert` needs `model_type: qwen3_5` in a copied config (the Hub config says `qwen3_5_text`).

## Evidence in requests

- Candidate evidence in the demo and the dataset was extracted from public pages; some of it is wrong (a few prices
  read from the wrong page). MARC weighs evidence as given; it cannot check it.
