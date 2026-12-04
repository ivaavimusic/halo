# MARC run registry

Every job of the project, one row each, rendered from `registry.jsonl` by `python3 -m marc.runs.registry render`.
The JSON line holds the full record: image, config, dataset revisions, hyperparameters, metrics, artifacts, notes.

Total recorded cost: $20.46 (HF Jobs $17.70, Nebius Token Factory $2.61, TypeSafe API $0.15).

| run_id | kind | start_utc | minutes | platform | hardware | commit | seed | cost_usd | status | headline |
|---|---|---|---|---|---|---|---|---|---|---|
| hf-6b125ebf | infra-check | 2026-12-04T06:33:39Z | 0.05 | HF Jobs | cpu-basic |  | None | 0.00 | COMPLETED | user namespace can run jobs (org namespace: 402, no prepaid credit) |
| hf-6b125fa7 | smoke: sft 12 steps + eval (hf backend, 32 rows) | 2026-12-04T06:37:33Z | 17.0 | HF Jobs | h200 (1x H200) | a26ce5a6 | 42 | 1.42 | COMPLETED | pipeline works end to end (no schema hint) |
| hf-6b1263da | base eval (hf backend, 3 seeds) | 2026-12-04T06:55:26Z | 23.9 | HF Jobs | h200 (1x H200) | a26ce5a6 | 0 | 1.99 | CANCELED | no result: transformers generation too slow (no seed finished in 24 min); replaced by the vLLM backend |
| hf-6b1263d5 | round 1: full SFT (2 epochs) + trained eval | 2026-12-04T06:55:26Z | 51.0 | HF Jobs | h200 (1x H200) | a26ce5a6 | 42 | 4.25 | CANCELED after training completed | SFT completed (542/542 steps, eval loss 0.433); checkpoint-542 saved; job then cancelled by the agent because its in-job transformers eval was too slow |
| nebius-qwen3.8-27b-test | baseline probe: Qwen3.8-27B (Nebius), 3 + 12 rows | 2026-12-04T07:05:00Z | 1.0 | Nebius Token Factory | hosted API | 18cc8453 | None | 0.04 | COMPLETED | without the schema hint the model invents key names; with it, 12-row EM 0.75 |
| hf-6b1269c6 | smoke: base eval, vLLM backend, schema hint, 200 rows | 2026-12-04T07:20:43Z | 9.8 | HF Jobs | h200 (1x H200) | 0af75d1d | 0 | 0.82 | COMPLETED | vLLM backend works, 200 rows in ~6 s; image lacks datasets (job pip-installed it), fixed in 97568241 so no install is needed |
| nebius-qwen3.8-27b | baseline: Qwen3.8-27B (Nebius), full eval, schema hint, no thinking, greedy | 2026-12-04T07:27:00Z | 6 | Nebius Token Factory | hosted API | 0af75d1d | None | 2.57 | COMPLETED | EM 0.871, hard viol 0.037, typed acc 0.881 |
| hf-6b126ff7 | round 1 eval: base + trained, vLLM, 3 seeds | 2026-12-04T07:47:00Z | 23.9 | HF Jobs | h200 (1x H200) | 97568241 | 0,1,2 | 1.99 | FAILED (no report) | every run crashed in the general check: the vLLM image has no pyarrow, and the report was written only at the end; fixed in 9d66ff2e |
| hf-6b12705e | baselines: xMESH (max 8192) + CLEF-flash (max 16384), typed payload | 2026-12-04T07:48:51Z | 13.8 | HF Jobs | h200 (1x H200) | 21e69ab3 | None | 1.15 | COMPLETED | typed acc: xMESH 0.333, CLEF-flash 0.767 (batch 1, H200) |
| jev-test | baseline probe: Jev (TypeSafe API), 3 rows | 2026-12-04T08:00:00Z | 0.1 | TypeSafe API | hosted API | 21e69ab3 | None | 0.00 | BLOCKED | HTTP 401 with TYPESAFE_API_KEY from x402Studio .env.local; the working key is in the macOS Keychain, which agents must not read. Needs a valid key in .env |
| hf-6b1282a4 | round 1 eval (retry): base + trained, vLLM, 3 seeds + trained native prompt | 2026-12-04T09:06:49Z | 17.7 | HF Jobs | h200 (1x H200) | 9d66ff2e | 0,1,2 | 1.47 | COMPLETED | trained EM 0.926 vs base 0.261; typed 0.960 vs 0.364; hard viol 0.023 vs 0.423; ARC 0.660 vs 0.620; MMLU 3-seed mean 0.468 vs 0.459 |
| hf-6b1288ea | baselines: Kev-0.8B (own server) + Laya (install failed) | 2026-12-04T09:33:37Z | 15.8 | HF Jobs | h200 (1x H200) | 2632f414 | None | 1.32 | PARTIAL | Kev typed acc 0.600 (rescored at 2b3f... locally: the first parser read 'answer', Kev returns 'choice'); Laya not run: uv venv/install failed |
| hf-6b128cf9 | baseline: Laya (pip laya 0.5.12, Router), default and multilingual max_len 8192 | 2026-12-04T09:50:54Z | 8.7 | HF Jobs | h200 (1x H200) | c31db3da | None | 0.72 | COMPLETED | Laya typed acc 0.212 (Router default, 512-token English checkpoint) / 0.204 (multilingual, max_len 8192) |
| hf-6b128d6e | round 1 calibration: trained model on SFT held-out split (192 MARC rows, Halo's 2% split, seed 42) | 2026-12-04T09:52:54Z | 13.0 | HF Jobs | h200 (1x H200) | daf298cf | 0 | 1.09 | COMPLETED | held-out EM 0.943; stated confidence uninformative (AUROC 0.435); post-hoc calibration not shipped |
| hf-6b129153 | round 1 calibration fix: decision-token probability as confidence (trained + base on eval, trained on held-out) | 2026-12-04T10:09:31Z | 17.8 | HF Jobs | h200 (1x H200) | 88c90a50 | 0 | 1.48 | COMPLETED | token confidence: eval ECE 0.108 -> 0.023, Brier 0.086 -> 0.053, AUROC 0.435 -> 0.857 (no retrain) |
| typesafe-jev-1.14 | baseline: Jev (TypeSafe API, jev-latest = jev-1.14.0), typed payload, 1,000 rows | 2026-12-04T10:20:00Z | 4 | TypeSafe API | hosted API | 88c90a50 | None | 0.15 | COMPLETED | Jev typed acc 0.906 (mode 0.926, single 0.932), 0.39 s p50, $0.00016/call |
