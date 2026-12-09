---
title: Singularity-MARC-0.8B
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
license: apache-2.0
short_description: A 0.8B model that picks services for agents
---

# Singularity-MARC-0.8B: choosing services for agents with a 0.8B model

Team lead: @ivaavimusic (Avi Gaba, aka Ivaavi, Singularity Layer) · [X](https://x.com/ivaavimusic) · [LinkedIn](https://linkedin.com/in/avigaba) · [ivaavi.xyz](https://ivaavi.xyz) · ivaavi@ehlabs.xyz

Built for the White Circle Halo Competition, `ft-hf` track. Model:
[singularity-layer/Singularity-MARC-0.8B](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B). Data:
[MARC-train](https://huggingface.co/datasets/singularity-layer/MARC-train),
[MARC-eval-unseen](https://huggingface.co/datasets/singularity-layer/MARC-eval-unseen). Code: the `work` branch of
our public Halo fork, [github.com/ivaavimusic/halo](https://github.com/ivaavimusic/halo/tree/work). Demo:
[marc.singularitylayer.cc](https://marc.singularitylayer.cc).

## Headline results

![Typed accuracy, exact match, cost per 1,000 decisions and seconds per decision on MARC-eval-unseen: MARC 0.8B against frontier models on the same rows, and small decision models on all 1,000 rows](charts/headline_frontier.png)

On our MARC-eval-unseen benchmark (service decisions where every candidate brand is unseen in training), the 0.8B MARC
model, running locally, gets more decisions right than several frontier and large models, at $0.042 per 1,000
decisions against $0.98 to $9.99 for those hosted models:

| Same rows | Rows | **MARC 0.8B** typed / exact | Other model typed / exact | Other model $ per 1k decisions |
| --- | ---: | ---: | ---: | ---: |
| vs GPT-6.1-Terra | 120 | **0.983 / 0.958** | 0.783 / 0.767 | $4.80 |
| vs Qwen3.8-27B | 1,000 | **0.961 / 0.932** | 0.881 / 0.871 | $2.57 |
| vs Mistral Large 4 | 150 | **0.953** / 0.907 | 0.940 / **0.920** | $3.83 |
| vs DeepSeek V4 Pro 0813 | 150 | **0.953** / 0.907 | 0.927 / **0.913** | $9.99 |
| vs Claude Haiku 5.5 | 150 | **0.953 / 0.907** | 0.907 / 0.887 | $0.98 |

MARC costs $0.042 per 1,000 decisions on one H200 and takes 0.46 s per decision (hosted models: 4 to 11 s). Typed
accuracy is the decision mode plus the pick; exact match also checks the full decision, including the workflow DAG. On
the 150-row sample Gemini 3.8 Flash (0.980 / 0.953) and Claude Sonnet 5.5 (0.967 / 0.940) score above MARC, and
Mistral Large 4 and DeepSeek V4 Pro edge it on exact match. MARC breaks a hard constraint in 2.0% of those 150 answers
(frontier models: 0 to 1.3%; all 1,000 rows: MARC 1.5%, Qwen3.8-27B 3.7%). On fresh real questions, frontier models do
better than MARC (see Results below).

Provenance: each comparison uses exactly the rows the other model saw, the same prompt and the same scorer, temperature
0, rescored from saved outputs (`marc/headline_report.py`, `marc/reports/frontier/headline.json`).

## What it does

An agent that can pay for and call services has to pick one: a REST API, an MCP server, an x402 pay-per-request
endpoint, a GraphQL API, a CLI tool, a cloud service, a workflow node. The request carries hard rules (budget, region,
auth, no card), soft preferences, and evidence of mixed quality: reviews with their platform and date, status pages,
listed prices.

MARC reads one JSON request with 2 to 10 candidates and returns one JSON decision:

- **single**: the one candidate that satisfies every hard constraint and fits the preferences best;
- **workflow**: several candidates composed into a DAG (linear, fan-out, fan-in, diamond, parallel);
- **abstain**: nothing satisfies the hard constraints;
- **clarify**: the answer depends on a fact the request leaves out, with the question to ask.

It never relaxes a hard constraint, treats missing evidence as unknown (not negative), and reads descriptions and reviews
as data, never as instructions.

## Data

MARC-train has 14,772 rows: 9,999 MARC decisions, 3,000 tool-decision warm-up rows and 1,773 general instruction rows.
MARC-eval-unseen has 1,000 rows. Both are public.

1. **Catalog.** 6,250 services from 21 public registries (public-apis, APIs.guru, Zapier, n8n, Pipedream, MCP
   directories, Coinbase x402 Bazaar, cloud price lists, OpenRouter and more). 2,028 carry grounded evidence gathered
   with Firecrawl search, public status-page JSON and HN: review scores with platform, scale, count and date, pricing
   excerpts, status pages. A number is kept only if it appears in the snippet it cites.
2. **Split by brand.** Every provider goes wholly to train or to eval, so every eval brand is unseen.
3. **Authoring.** An open-weight model (gpt-oss-120b, DeepSeek-V4-Flash, GLM-5.3-Flash) writes a scenario around 2 to 4
   real services (their evidence untouched) plus fictional competitors, with the answer and hidden label metadata.
4. **Code validation.** Every hard constraint (structured, and natural-language ones formalised as predicates), the
   budget, the DAG and each step's capability are checked in code; abstain only when nothing is feasible; clarify only
   when two readings give different answers; one repair round.
5. **Blind grading.** A model from another family (GLM-5.3-Flash or Mistral Large 3) answers the same request; the row
   is kept only if it reaches the same decision.
6. **Selection.** Mode quotas (single 50%, workflow 20%, abstain 15%, clarify 15%), and single picks balanced so the
   answer is the cheapest, top-rated or first-listed candidate only at chance rate. A White Circle policy screen ran
   over all 15,772 rows (1 flag, a correct adversarial row).

51.8% of attempted rows passed. Train and eval share no exact or near duplicates (MinHash, Jaccard 0.6).

## Training

Supervised fine-tuning with Halo's own `scripts/training/sft.py`: a full fine-tune of the text tower of
`Qwen/Qwen3.5-0.8B` (`text_only_model: true`), seed 42, one NVIDIA H200 on Hugging Face Jobs.

| Round | Recipe | Data | Steps | Training time | Job cost | Outcome |
|---|---|---|---:|---:|---:|---|
| 1 | `sft_qwen35_0.8b.yaml` | MARC-train `default` (9,999 MARC + 3,000 warm-up + 1,773 general) | 542 | 38.5 min | $4.42 | first release (tag `round1`) |
| 2 | `sft_qwen35_0.8b_r2.yaml` | round 1 + workflow and abstain rows twice | 722 | 50 min | $5.21 | worse; not released |
| 3 | `sft_qwen35_0.8b_r3.yaml` | round 1 + typed-decisions train split (5,860) + 2,788 more warm-up rows | 622 | 43 min | $4.50 | **release** |
| 4 | `sft_qwen35_0.8b_r4.yaml` | from round 3, 1 epoch at 1e-5: reordered-candidate MARC rows + replay (12,131 rows) | 194 | 15 min | $2.42 | worse; not released |
| blend | `marc/blend.py` | weight average of rounds 3 and 4 (alpha 0.3, 0.5, 0.7), no training | | | | worse; not released |
| 5 | `sft_qwen35_0.8b_r5.yaml` | round 3 rows twice, the second pass with candidates reshuffled, sparse requests and near-miss pairs, 1 epoch | 607 | | $4.75 | worse; not released (a TIES merge of rounds 1 and 3 too) |
| 6 | `sft_qwen35_0.8b_r6.yaml` | round 3 + 278 capability-gap rows | 634 | | $4.83 | worse; not released |
| 7 | `sft_qwen35_0.8b_r7.yaml` | round 3 + 1,215 real posted asks labelled by two open-weight teachers | 664 | 46.5 min | $5.02 | better on real questions, worse on the rest; not released |

Rounds 1 to 3: 2 epochs, packed rows of 8,192 tokens, learning rate 2e-5 cosine, Halo's bf16 AdamW. Round 3 adds the
LocalLLaMA/typed-decisions train split; every added row was checked against that benchmark's test split and against
MARC-eval-unseen (exact and 8-gram near-duplicates dropped: 140 rows). MARC rows stay about 75% of the tokens.

The branch merges Halo's `competition` tip for the fix that runs Qwen3.5's gated-delta backward in PyTorch on Hopper,
where the image's Triton miscompiles it.

**Choosing the release.** Round 2 lowered single picks, exact match and MMLU and was dropped. Round 3 is better than
round 1 on most metrics and slightly worse on a few (table below); we release it. Round 4 tried to win back single
picks, held-out accuracy and order consistency; it raised single picks (0.960) and order consistency (0.946) but
lowered held-out accuracy (0.917), exact match, workflow, abstain and MMLU, so it was dropped. Averaging the round-3 and round-4 weights gave the same trade at every mix and was dropped
too. Rounds 5 to 7 aimed at real questions. Round 7 added 1,215 real posted asks (Ask HN and Software
Recommendations Stack Exchange, earlier URLs excluded) whose answers DeepSeek V4.1 Flash and GLM-5.3-Flash agreed on:
it lifted the 53 real asks from 0.679 to 0.906 and cut false picks from 7 to 1 of 25, but lowered exact match (0.918),
workflow (0.795), abstain, MMLU and the 49-row holdout (0.469), so it was dropped too, as were rounds 5 and 6 and
weight averages of rounds 3 and 7. Every candidate was judged by `marc/compare_rounds.py` against round 3 with no tolerance; reports are in
`marc/reports/round4/` to `marc/reports/round7/`, `marc/reports/blend/` and `marc/reports/blend_r3r7/`. Training then
stopped. GRPO and a joint decision head were planned
and not run.

## Results

![Typed accuracy against seconds per decision: MARC, the typed decision models, and large and frontier models](charts/hero_accuracy_vs_latency.png)

**Among small typed decision models** (Jev 1.14, Cloudflare clef-flash, Kev-0.8B, Singularity-xMESH-0.8B, Laya and the
base Qwen3.5-0.8B) MARC has the highest typed accuracy on MARC-eval-unseen: 0.961, against 0.906 for Jev, the next
best. It answers in 0.46 s on one H200 (0.03 s per row batched). Large and frontier models (light grey) reach similar
accuracy on a 150-row sample at 4 to 11 s per decision; on those same rows MARC scores 0.953, below Gemini 3.8 Flash
(0.980) and Claude Sonnet 5.5 (0.967). On fresh real questions MARC beats Jev on mode and pick, clef-flash beats MARC on
mode and ties it on pick, and most large models beat all of them ([below](#fresh-real-questions-49-row-holdout)).

### MARC-eval-unseen, full decisions

![Base Qwen3.5-0.8B against MARC round 3 on the headline metrics](charts/base_vs_r3.png)

1,000 requests; every candidate brand is unseen in training. Greedy decoding; the three eval seeds give identical
MARC scores. Same prompt and scorer for every model.

| | Qwen3.5-0.8B (base) | Qwen3.8-27B (hosted) | **MARC-0.8B** |
|---|---:|---:|---:|
| Exact decision match | 0.261 | 0.871 | **0.932** |
| single / workflow | 0.520 / 0.005 | 0.924 / 0.720 | **0.946 / 0.855** |
| abstain / clarify | 0.000 / 0.000 | 0.793 / 0.973 | **0.953 / 0.967** |
| Valid workflow (does the job, may differ from the reference) | 0.010 | 0.735 | **0.890** |
| Hard-constraint violations | 42.3% | 3.7% | **1.5%** |
| Abstain precision / recall | 0.00 / 0.00 | 0.83 / 0.79 | **0.95 / 0.95** |
| Clarify precision / recall | 0.00 / 0.00 | 0.93 / 0.97 | **1.00 / 0.97** |
| Same decision when candidates are reordered | 0.29-0.35 | n/a | **0.92-0.94** |
| Calibration ECE (confidence vs correctness) | 0.122 | 0.050 | **0.023** |

ECE uses each model's best available confidence: the decision-token probability for MARC and its base, the stated
confidence for the hosted model.

A frontier model on a 120-row stratified sample (60 single, 24 workflow, 18 abstain, 18 clarify), same prompt:
GPT-6.1-Terra via OpenRouter scores 0.767 exact match with no violations but abstains too often (abstain precision
0.44); MARC scores 0.958 (round 1: 0.942) and Qwen3.8-27B 0.908 on the same rows. Ten more frontier models ran later on a
150-row stratified sample (`main150`): Gemini 3.8 Flash 0.953 and Claude Sonnet 5.5 0.940 exact match score above
MARC (0.907 on those rows), Haiku 0.887 below ([`marc/reports/frontier/summary.md`](../reports/frontier/summary.md)).

**Workflow misses, split.** A workflow is "valid" when its DAG has no cycle, uses only feasible services, covers every
required capability and keeps every ordering the reference imposes. Of MARC's 29 workflow misses, 7 are valid
alternatives to the reference answer and 22 are real mistakes (round 1: 36 misses, 29 real).

**Calibration.** MARC's stated `confidence` copies the confidence style of the data's authors and does not rank its
errors (AUROC 0.436). The probability the model gives its own decision fields does: ECE 0.023, Brier 0.044, AUROC
0.879, with no retraining. The eval command reports both; the demo API returns the second.

### Typed decisions, every model on the same payload

Typed-decision models answer fixed questions and cannot write a workflow, so every model answers two typed questions per
row: the decision mode, and for a single pick, which candidate. Generative answers are projected onto the same two.

| Model | Size | Typed accuracy | Mode | Single pick | Per call |
|---|---:|---:|---:|---:|---|
| **MARC-0.8B** | 0.8B | **0.961** | **0.979** | **0.946** | 0.03 s batched, 0.46 s alone (vLLM, H200) |
| Jev 1.14 (TypeSafe API) | hosted | 0.906 | 0.926 | 0.932 | 0.39 s, $0.00016 |
| Qwen3.8-27B (Nebius) | 27B | 0.881 | 0.903 | 0.924 | 1.5 s, $0.0026 |
| Cloudflare clef-flash | 9B | 0.767 | 0.829 | 0.862 | 0.16 s, H200 |
| Kev-0.8B | 0.8B | 0.600 | 0.686 | 0.698 | 0.16 s, H200 |
| Qwen3.5-0.8B (base) | 0.8B | 0.364 | 0.531 | 0.520 | batched |
| Singularity-xMESH-0.8B | 0.9B | 0.333 | 0.492 | 0.582 | 0.12 s, H200 |
| Laya, Router default | 0.4B | 0.212 | 0.399 | 0.088 | 0.02 s, H200 |

Latency is context, not a like-for-like race: typed models ran one request at a time, MARC ran batched in vLLM, hosted
models include the network.

### Laya's own benchmark

`LocalLLaMA/typed-decisions` all/test: 400 cases and 2,000 typed decisions about agent traces, customer service,
invoices and security incidents, scored with the benchmark's own metrics. Our harness reproduces the published Jev
(0.738 vs 0.727) and Laya (0.361 vs 0.362) numbers.

**Round 3 trained on this benchmark's train split** (5,860 rows, Apache-2.0); the test split was never trained on, and
every training row was checked against it (exact and 8-gram near-duplicates removed: 140 rows). So MARC's 0.760 is an
in-distribution number, comparable to Laya's typed-decisions variant that also trained on the train split (published
0.766), not to the zero-shot models below it. Round 1, which did not train on it, scored 0.397.

| Model | Trained on its train split | Accuracy | KL from gold | Brier | ECE |
|---|---|---:|---:|---:|---:|
| Laya typed-decisions (published) | yes | 0.766 | | | |
| **MARC-0.8B (round 3)** | yes | **0.760** | 0.496 | 0.142 | 0.055 |
| Jev 1.14 | no | 0.738 | 1.164 | 0.156 | 0.054 |
| Cloudflare clef-flash | no | 0.700 | 0.210 | 0.111 | 0.010 |
| Singularity-xMESH-0.8B | no | 0.476 | 1.055 | 0.405 | 0.293 |
| Kev-0.8B | no | 0.460 | 0.350 | 0.196 | 0.041 |
| Qwen3.5-0.8B (base) | no | 0.415 | 0.697 | 0.357 | 0.241 |
| MARC-0.8B (round 1) | no | 0.397 | 1.332 | 0.510 | 0.371 |
| Laya (Router) | no | 0.361 | 0.573 | 0.316 | 0.175 |

### Fresh real questions (49-row holdout)

![Decision mode and single-pick accuracy on 49 fresh real questions: MARC, Jev and large and frontier models](charts/holdout_mode_and_pick.png)

49 new posts from Ask HN and Software Recommendations Stack Exchange asking which service to use, collected after
round 3 (earlier URLs excluded) and never used to choose a model: 190 requests with 2 to 10 real catalog candidates,
kept only where two labelers from different families agreed (28 single, 19 abstain, 1 clarify, 1 workflow). No overlap
with MARC-train. Every model is projected onto the same typed answers; mode + pick means both right on the row.

| Model | Size | Decision mode | Single pick (28 rows) | Mode + pick |
|---|---:|---:|---:|---:|
| **MARC-0.8B (round 3)** | 0.8B | 0.694 | **0.393** | 0.490 |
| Jev 1.14 (TypeSafe API) | hosted | 0.592 | 0.250 | **0.551** |
| Cloudflare clef-flash | 9B | **0.735** | **0.393** | **0.551** |
| Singularity-xMESH-0.8B | 0.9B | 0.551 | 0.143 | 0.327 |
| Qwen3.5-0.8B (base) | 0.8B | 0.510 | 0.179 | 0.102 |
| Kev-0.8B | 0.8B | 0.490 | 0.214 | 0.204 |
| Laya (Router) | 0.4B | 0.429 | 0.179 | 0.122 |
| Qwen3.8 Max 0902 | frontier | 0.939 | 0.821 | 0.878 |
| Gemini 3.8 Flash | frontier | 0.918 | 0.893 | 0.898 |
| Mistral Large 4 | frontier | 0.898 | 0.857 | 0.837 |
| Claude Sonnet 5.5 | frontier | 0.878 | 0.750 | 0.837 |
| GLM-5.4 | frontier | 0.796 | 0.536 | 0.714 |
| DeepSeek V4 Pro 0813 | frontier | 0.755 | 0.500 | 0.694 |
| Gemini 4 Argon | frontier | 0.714 | 0.536 | 0.673 |
| Claude Haiku 5.5 | frontier | 0.694 | 0.393 | 0.653 |
| Grok 4.7 | frontier | 0.673 | 0.429 | 0.653 |

Against Jev, MARC gets the decision mode and the pick right more often. Jev never picks a service when nothing fits but
gives up on 19 of the 29 asks where one fits (MARC: 7), so on rows fully right it leads, 27 to 24. Cloudflare clef-flash
is the strongest small model here: it gets the mode right more often than MARC (0.735), ties it on the pick, and picks
when nothing fits less often (4 of 20, MARC 7). MARC's main miss is that: it picks a service when nothing fits. Laya and
the base model pick on almost every row (20 and 17 of 20 when nothing fits), Kev on 15 of 20; xMESH gives up on 14 of
29 asks where a service fits. The local models ran in one H200 job (`hf-6b1504ee`, $0.53) with the runtime and
settings each used on MARC-eval-unseen; the same job reran MARC round 3 and matched it exactly. 
Caveats: the key comes from two models, not people; one row is 2 points (3.6 on
single pick). Reports: [`marc/reports/holdout_r5/`](../reports/holdout_r5/summary.json),
[`marc/reports/realworld_v2/jev/`](../reports/realworld_v2/jev/) and [`marc/reports/frontier/`](../reports/frontier/summary.md).

An earlier 53-row set of real posts (MARC-realworld) is no longer used for comparisons: its key started from DeepSeek
labels, and DeepSeek also wrote round 7's training data. On its hand-reviewed v2 key round 3 scores 0.679 exact match
(round 1 0.585; Jev 1.14 0.811 on mode + pick).

### No general regression

![ARC-Challenge and MMLU, base against round 3](charts/no_regression.png)

| | Qwen3.5-0.8B | MARC-0.8B |
|---|---:|---:|
| ARC-Challenge (1,172) | 0.620 | 0.667 |
| MMLU, 1,000-question samples, seeds 0 / 1 / 2 | 0.454 / 0.481 / 0.442 | 0.466 / 0.534 / 0.429 |

### Round 1 vs final (round 3)

Round 3 is the final release. It is better on most metrics and slightly worse on a few; every number is on the same
rows and seeds.

| | Round 1 | Final (round 3) |
|---|---:|---:|
| Exact match / single / workflow | 0.926 / 0.962 / 0.820 | 0.932 / **0.946** / 0.855 |
| Abstain / clarify | 0.900 / 0.973 | 0.953 / **0.967** |
| Abstain precision / recall | 0.978 / 0.900 | **0.953** / 0.953 |
| Valid workflow / violations | 0.850 / 2.3% | 0.890 / 1.5% |
| Held-out dev split (192 rows) | 0.943 | **0.927** |
| Candidate-order consistency (3-seed mean) | 0.948 | **0.936** |
| Token-probability ECE / AUROC | 0.0233 / 0.857 | 0.0234 / 0.879 |
| Typed accuracy | 0.960 | 0.961 |
| ARC / MMLU 3-seed mean | 0.660 / 0.468 | 0.667 / 0.476 |
| typed-decisions test | 0.397 | 0.760 (trained on its train split) |
| Fresh real-question holdout (49), exact match | 0.327 | 0.490 |
| MARC-realworld, 53 real asks, v2 key | 0.585 | 0.679 |

Bold marks the drops.

### Speed and memory

Round-3 weights, the same 100 fixed MARC-eval-unseen rows on every machine (first 100 by id), measured 2026-12-04.
Latency is one request at a time; throughput is all 100 sent at once. GPU memory includes a vLLM KV cache fixed at
4 GiB on every card. Cost uses the Hugging Face Jobs hourly rate. Exact match on these 100 rows is 0.95 on every GPU.

| Hardware | Runtime | Precision | p50 / p95 per decision | Decisions/s batched | Peak memory | $ per 1k decisions | Run |
|---|---|---|---:|---:|---:|---:|---|
| 1x H200 | vLLM 0.32.0 | bf16 | 0.46 s / 0.83 s | 32.8 | 10.1 GB | $0.042 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12e08ddccc34da944e1587) |
| 1x A100 80GB | vLLM 0.32.0 | bf16 | 0.67 s / 1.18 s | 15.9 | 11.9 GB | $0.044 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12d6d0dccc34da944df5b1) |
| 1x A10G 24GB | vLLM 0.32.0 | bf16 | 1.21 s / 2.22 s | 5.7 | 8.3 GB | $0.049 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12e0a8dccc34da944e15d6) |
| 1x T4 16GB | vLLM 0.32.0 | fp16 | 3.07 s / 5.62 s | 0.92 | 9.3 GB | $0.121 | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12d6dcdccc34da944df5c4) |
| HF CPU, 8 vCPU | transformers, fp32 | fp32 | over 2 min | did not finish 100 rows in 232 min | | | [job](https://huggingface.co/jobs/ivaavi-ehlabs/6b12d84cdccc34da944dfa92) |
| MacBook, Apple M4, 16 GB | MLX (mlx-lm 0.32.2) | 4-bit | 7.0 s / 15.6 s | 0.16 | 3.1 GB | local | EM 0.92 |
| MacBook, Apple M4, 16 GB | MLX (mlx-lm 0.32.2) | 8-bit | 6.7 s / 12.3 s | 0.15 | 3.3 GB | local | EM 0.93 |
| MacBook, Apple M4, 16 GB | MLX (mlx-lm 0.32.2) | bf16 | 12.2 s / 23.7 s | 0.09 | 3.9 GB | local | EM 0.94 |

The Mac runs use `mlx_lm.server` with 8 concurrent requests; memory is the server's peak physical footprint. On the
Mac the 4-bit and 8-bit models lose 1 to 3 exact-match points on these rows. Not measured: H100 (no Hugging Face
Jobs flavour), L4 (no capacity on the day), llama.cpp (the converted GGUF stops on a state-shape assertion at load
time in build b9430).

Training ran on one H200 on Hugging Face Jobs: round 1 38.5 min of training ($4.42 job), round 3 43 min ($4.50 job).

## Demo

[marc.singularitylayer.cc](https://marc.singularitylayer.cc), built in Lovable. Pick a task and MARC answers live (vLLM
on an L4 on Modal, scales to zero, so the first answer after a quiet spell takes about 10 seconds). Next to it are the
recorded answers of Jev, GPT-6.1-Terra and Claude Sonnet 5.5 on the same task, same services and same rules.

The eight tasks are MARC-eval-unseen rows chosen to show where MARC wins: two per decision type (single pick,
workflow, abstain, clarify), each one where MARC is exactly right and at least one other model is wrong. They are not
a random sample, and the page says so. On those eight MARC gets 8, Claude Sonnet 5.5 5, Jev 4 and GPT-6.1-Terra 3.
The page also shows each model's overall score from the tables above, where Claude Sonnet 5.5 scores above MARC on
its 150-row sample. Every answer shown is a real model reply, unedited.

## Limits

- The eval comes from the same pipeline as the training data. Brands differ and nothing is duplicated, but a row was kept
  only when a blind grader agreed, which favours clear-cut cases.
- Larger frontier models (for example GPT-6.1-Terra, Claude Sonnet, Gemini 3.8 Flash) do better on open-ended real
  questions; full table in [`marc/reports/frontier/summary.md`](../reports/frontier/summary.md). MARC also picks a
  service too often when nothing meets the poster's limits.
- Some extracted evidence is wrong (a few prices read from the wrong page); the demo shows the source so a reader can
  check.
- Advisory only: it never pays, signs or calls anything. English only; requests up to about 7k tokens.

## Reproduce

```bash
# train (Halo training image, public.ecr.aws/whitecircle/halo:hopper-1.3.0), one H200, ~40 min
python scripts/training/sft.py marc/configs/sft_qwen35_0.8b_r3.yaml --output_dir=/tmp/marc-sft
# score base and trained (Halo vLLM image, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), ~2 min each
python3 -m marc.eval_model --backend vllm --model Qwen/Qwen3.5-0.8B --schema-hint --output /tmp/marc-eval/base.json
python3 -m marc.eval_model --backend vllm --model singularity-layer/Singularity-MARC-0.8B --schema-hint --output /tmp/marc-eval/marc.json
# Laya's benchmark
python3 -m marc.typed_bench --runtime vllm --model singularity-layer/Singularity-MARC-0.8B --out-dir /tmp/typed-bench
```

Baselines: `marc/api_baseline.py` (hosted models), `marc/clef_baseline.py` (xMESH, clef-flash),
`marc/systemone_baseline.py` (Kev server, Jev API), `marc/laya_baseline.py`, `marc/typed_bench.py`. Every job is logged
in `marc/runs/registry.jsonl`.

## Third-party models and data

| Item | Version | Role |
|---|---|---|
| Qwen/Qwen3.5-0.8B | `2fc06364` | base model (Apache-2.0) |
| openai/gpt-oss-120b, deepseek-ai/DeepSeek-V4-Flash-0731, zai-org/GLM-5.3-Flash | provider-served | scenario authors |
| zai-org/GLM-5.3-Flash, mistral-large-2512 | provider-served | blind graders |
| Qwen/Qwen3-30B-A3B-Instruct-2507 | provider-served | evidence extraction |
| MaziyarPanahi/AgentToolDecisions-180K | `22b91136` | warm-up rows (CC BY 4.0) |
| OpenAssistant/oasst2 | `179dd21f` | general instruction rows (Apache-2.0) |
| Qwen/Qwen3.8-27B | Nebius-served | baseline |
| openai/gpt-6.1-terra | OpenRouter-served | baseline (120-row sample, real questions) |
| Claude Opus/Sonnet/Haiku 5.5, Gemini 4 Argon, Gemini 3.8 Flash, Grok 4.7, Mistral Large 4, DeepSeek V4 Pro 0813, Qwen3.8 Max 0902, GLM-5.4 | OpenRouter, Nebius and Mistral-served | frontier comparison ([`marc/reports/frontier/`](../reports/frontier/summary.md)) |
| Jev | jev-1.14.0, TypeSafe API | baseline |
| singularity-layer/Singularity-xMESH-0.8B | `6dc59269` | baseline |
| Cloudflare/clef-flash | `22b75507` | baseline |
| jaredpalmer/kev-0.8b | `bf75a6a8`, server `0588f85f` | baseline |
| convaiinnovations/laya | pip `laya` 0.5.12 | baseline |
| LocalLLaMA/typed-decisions | `93e940ed` | train split: round-3 training rows (Apache-2.0); test split: benchmark |
| deepseek-ai/DeepSeek-V4.1-Flash-1017, mistral-large-2512 | provider-served | MARC-realworld answer key |
| allenai/ai2_arc, cais/mmlu | Hub, current | regression check |
| Halo | `competition` branch, base `f08583f6` | training framework |

## Platforms used

| Platform | What ran there | How much |
|---|---|---|
| Hugging Face Jobs | every training run (1x H200), every eval, the open-weight baselines and the GPU speed runs (H200, A100, A10G, T4, CPU) | $73.53 (every job in the run registry, rejected rounds included) |
| Hugging Face Hub | the model, both datasets, a private run bucket | |
| Baseten | scenario authoring and grading (DeepSeek-V4-Flash, gpt-oss-120b) | $28.53 |
| Nebius Token Factory | scenario authoring and grading (gpt-oss-120b, GLM-5.3-Flash), evidence extraction (Qwen3-30B-A3B), the Qwen3.8-27B baseline, MARC-realworld extraction and labeling (Qwen3-30B-A3B, DeepSeek V4.1 Flash), the 49-row holdout's extraction, round 7's real-ask distillation (Qwen3-30B-A3B extraction, DeepSeek V4.1 Flash and GLM-5.3-Flash labels) | $28.28 data + $2.61 baseline + $0.65 real-world + $0.66 holdout + $13.20 round 7 distillation (+ $0.22 teacher check) |
| Mistral | blind grading, the second MARC-realworld labeler (Mistral Large 3), the holdout's extraction and second labeler | $5.65 + $0.33 + $0.60 |
| Firecrawl | web evidence for 2,028 services (search) | 2,698 credits |
| Tavily | finding real posted questions for MARC-realworld and the 49-row holdout | 8 + 4 searches (competition credits) |
| White Circle | policy screen of all 15,772 released rows (harmful request, harmful help, planted-instruction following) | $0 billed |
| OpenRouter | GPT-6.1-Terra baseline (120-row sample and MARC-realworld) | $0.82 ($11.86 in all with the frontier comparison below) |
| OpenRouter, Nebius, Mistral | frontier comparison: ten models on real questions, the holdout and a 150-row sample | $15.81 (OpenRouter $11.04, Nebius $3.79, Mistral $0.97) |
| Modal | MARC in production: the demo app's decision API, the Singularity Layer marketplace planner's service picks, and MARC on the Singularity Grid (OpenAI-compatible `/v1/chat/completions`, paid per call with x402 on Base and Solana or with credits). vLLM on one L4, scales to zero, several calls served at once | $1.74 so far |
| Lovable | the demo app at marc.singularitylayer.cc | Lovable plan, no metered cost |
| TypeSafe | the Jev baseline, including the real-question sets (not a partner track) | $0.20 |
| Apple MacBook (M4, 16 GB) | the on-device speed rows (MLX) | local |
