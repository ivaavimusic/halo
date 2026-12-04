# MARC run registry

Every job of the project, one row each, rendered from `registry.jsonl` by `python3 -m marc.runs.registry render`.
The JSON line holds the full record: image, config, dataset revisions, hyperparameters, metrics, artifacts, notes.

Total recorded cost: $6.84 (HF Jobs $4.23, Nebius Token Factory $2.61).

| run_id | kind | start_utc | minutes | platform | hardware | commit | seed | cost_usd | status | headline |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-6b125ebf | infra-check | 2026-12-04T06:33:39Z | 0.05 | HF Jobs | cpu-basic |  | None | 0.00 | COMPLETED | user namespace can run jobs (org namespace: 402, no prepaid credit) |
| hf-6b125fa7 | smoke: sft 12 steps + eval (hf backend, 32 rows) | 2026-12-04T06:37:33Z | 17.0 | HF Jobs | h200 (1x H200) | a26ce5a6 | 42 | 1.42 | COMPLETED | pipeline works end to end (no schema hint) |
| hf-6b1263d5 | round 1: full SFT (2 epochs) + trained eval | 2026-12-04T06:55:26Z | None | HF Jobs | h200 (1x H200) | a26ce5a6 | 42 | None | RUNNING |  |
| hf-6b1263da | base eval (hf backend, 3 seeds) | 2026-12-04T06:55:26Z | 23.9 | HF Jobs | h200 (1x H200) | a26ce5a6 | 0 | 1.99 | CANCELED | no result: transformers generation too slow (no seed finished in 24 min); replaced by the vLLM backend |
| nebius-qwen3.8-27b-test | baseline probe: Qwen3.8-27B (Nebius), 3 + 12 rows | 2026-12-04T07:05:00Z | 1.0 | Nebius Token Factory | hosted API | 18cc8453 | None | 0.04 | COMPLETED | without the schema hint the model invents key names; with it, 12-row EM 0.75 |
| hf-6b1269c6 | smoke: base eval, vLLM backend, schema hint, 200 rows | 2026-12-04T07:20:43Z | 9.8 | HF Jobs | h200 (1x H200) | 0af75d1d | 0 | 0.82 | COMPLETED | vLLM backend works, 200 rows in ~6 s; image lacks datasets (job pip-installed it), fixed in 97568241 so no install is needed |
| nebius-qwen3.8-27b | baseline: Qwen3.8-27B (Nebius), full eval, schema hint, no thinking, greedy | 2026-12-04T07:27:00Z | 6 | Nebius Token Factory | hosted API | 0af75d1d | None | 2.57 | COMPLETED | EM 0.871, hard viol 0.037, typed acc 0.881 |
