# Frontier comparison (round 6, 2026-12-05)

Same prompts MARC reads (schema hint), temperature 0, one call per row, scored from saved outputs with the same parser
(`python3 -m marc.frontier_report`, table in `summary.json`, raw outputs in `runs/`). API spend **$15.81**
(OpenRouter $11.04, Nebius $3.79, Mistral $0.97; includes a $0.40 three-row pilot per model).

| Model (route) | Main EM, 150 rows | Real-world v2 (53) | False picks /25 | Give-ups /22 | Holdout (49) | $ |
|---|---:|---:|---:|---:|---:|---:|
| MARC r3 (live) | 0.907 | 0.679 | 7 | 5 | 0.490 | |
| MARC r6 (rejected) | 0.893 | 0.717 | 7 | 4 | 0.408 | |
| GPT-6.1-Terra (earlier run) | | 0.849 | 0 | 7 | | |
| Claude Opus 5.5 (OpenRouter) | | 0.943 | 1 | 1 | | 1.43 |
| Claude Sonnet 5.5 (OpenRouter) | 0.940 | 0.887 | 2 | 2 | 0.837 | 3.29 |
| Claude Haiku 5.5 (OpenRouter) | 0.887 | 0.849 | 0 | 8 | 0.653 | 0.24 |
| Gemini 4 Argon, Pro tier (OpenRouter) | | 0.906 | 1 | 4 | 0.653 | 1.98 |
| Gemini 3.8 Flash (OpenRouter) | 0.953 | 0.981 | 1 | 0 | 0.898 | 0.99 |
| Grok 4.7 (OpenRouter) | | 0.887 | 1 | 4 | 0.653 | 1.36 |
| Mistral Large 4 (Mistral) | 0.920 | 0.962 | 2 | 0 | 0.837 | 0.96 |
| DeepSeek V4 Pro 0813 (Nebius) | 0.913 | 0.906 | 0 | 3 | 0.694 | 2.50 |
| Qwen3.8 Max 0902 (OpenRouter) | | 0.962 | 0 | 0 | 0.878 | 1.43 |
| GLM-5.4 (Nebius) | | 0.906 | 1 | 2 | 0.714 | 1.22 |

Main EM = a 150-row seed-0 sample of MARC-eval-unseen, stratified 75 single / 30 workflow / 23 abstain / 22 clarify
(ids in `main150_s0_ids.txt`); MARC rows are its seed-0 eval outputs on the same ids. GPT's earlier 120-row sample used
other rows, so it is not shown there.

## Reading

- Every frontier model beats MARC on real asks (0.85-0.98 vs 0.68-0.72) and on the holdout (0.65-0.90 vs 0.41-0.49).
  MARC's lead is only on its own synthetic eval, and even there Gemini 3.8 Flash (0.953) and Sonnet (0.940) are ahead
  of r3 (0.907) on this sample; Haiku (0.887) is behind.
- MARC's false picks (7/25) are the outlier: every frontier model makes 0-2.
- Caveats: n is small (one real-world row = 1.9 points, one holdout row = 2.0). Both real-ask keys started from labels
  by DeepSeek V4.1 Flash and Mistral Large 3, so the DeepSeek and Mistral rows may be flattered (the v2 key was then
  hand-reviewed; the holdout was not).

## Deviations from the brief (budget)

- Main-150 ran only for Sonnet, Haiku, Gemini Flash, Mistral Large and DeepSeek: all ten would have cost about $26 on
  their own (cap $25 for the whole task). The others got real-world + holdout only; Opus real-world only, as briefed.
- Reasoning set to "low" on OpenRouter and Mistral (Mistral Large 4 rejects "none"); Nebius models ran at their
  defaults; max 4,096 output tokens. OpenRouter `:batch` routes refuse chat/completions, so list prices were paid.
- "Gemini Pro" = Gemini 4 Argon (Google's flagship on OpenRouter; no "Pro"-named Gemini 4 is listed). "Qwen largest" =
  Qwen3.8 Max 0902 (2.4T MoE). "DeepSeek" = V4 Pro 0813 (largest). "GLM latest" = GLM-5.4.
