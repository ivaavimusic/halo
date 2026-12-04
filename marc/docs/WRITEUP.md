---
title: Singularity-MARC-0.8B
colorFrom: gray
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: A 0.8B decision model for choosing agent services, trained with Halo
---

# Singularity-MARC-0.8B: choosing services for agents with a 0.8B model

DRAFT for review. Not published.

Team lead: @ivaavimusic

Built for the White Circle Halo Competition, `ft-hf` track. Model:
[singularity-layer/Singularity-MARC-0.8B](https://huggingface.co/singularity-layer/Singularity-MARC-0.8B). Data:
[MARC-train](https://huggingface.co/datasets/singularity-layer/MARC-train),
[MARC-eval-unseen](https://huggingface.co/datasets/singularity-layer/MARC-eval-unseen). Code: the `work` branch of
our public Halo fork (link added at submission). Demo: (link added when the Lovable app is live).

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
| 1 | `sft_qwen35_0.8b.yaml` | MARC-train `default` (9,999 MARC + 3,000 warm-up + 1,773 general) | 542 | 38.5 min | $4.25 | first release (tag `round1`) |
| 2 | `sft_qwen35_0.8b_r2.yaml` | round 1 + workflow and abstain rows twice | 722 | 50 min | $5.21 | worse; not released |
| 3 | `sft_qwen35_0.8b_r3.yaml` | round 1 + typed-decisions train split (5,860) + 2,788 more warm-up rows | 622 | 43 min | $4.45 | **release** |

All rounds: 2 epochs, packed rows of 8,192 tokens, learning rate 2e-5 cosine, Halo's bf16 AdamW. Round 3 adds the
LocalLLaMA/typed-decisions train split; every added row was checked against that benchmark's test split and against
MARC-eval-unseen (exact and 8-gram near-duplicates dropped: 140 rows). MARC rows stay about 75% of the tokens.

The branch merges Halo's `competition` tip for the fix that runs Qwen3.5's gated-delta backward in PyTorch on Hopper,
where the image's Triton miscompiles it.

**Choosing the release.** Round 2 lowered single picks, exact match and MMLU and was dropped. Round 3 is better than
round 1 on most metrics and slightly worse on a few (table below); we release it. GRPO and a joint decision head were
planned and not run.

## Results

### MARC-eval-unseen, full decisions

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
| Same decision when candidates are reordered | 0.29-0.35 | not run | **0.92-0.94** |
| Calibration ECE (confidence vs correctness) | 0.122 | 0.050 | **0.023** |

ECE uses each model's best available confidence: the decision-token probability for MARC and its base, the stated
confidence for the hosted model.

A frontier model on a 120-row stratified sample (60 single, 24 workflow, 18 abstain, 18 clarify), same prompt:
GPT-6.1-Terra via OpenRouter scores 0.767 exact match with no violations but abstains too often (abstain precision
0.44); MARC scores 0.958 (round 1: 0.942) and Qwen3.8-27B 0.908 on the same rows.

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

### Real posted questions (MARC-realworld, 53 rows)

To check MARC beyond synthetic rows: 302 real posts asking which service to use (Ask HN, Software Recommendations
Stack Exchange, Reddit and GitHub), 142 of them turned into requests with 2 to 10 real catalog candidates, and an
answer key kept only where two labelers from different families (DeepSeek V4.1 Flash, Mistral Large 3) agreed: 53 rows
(23 single, 29 abstain, 1 workflow). No overlap with MARC-train. Not published yet.

| | Exact match | Mode | Single pick | Picked when nothing fits |
|---|---:|---:|---:|---:|
| GPT-6.1-Terra (OpenRouter) | 0.755 | 0.811 | 0.478 | 0/29 |
| **MARC-0.8B (round 3)** | **0.585** | 0.679 | 0.478 | 8/29 |
| MARC-0.8B (round 1) | 0.509 | 0.660 | 0.478 | 11/29 |
| Singularity-xMESH-0.8B (mode + pick only) | | 0.528 | 0.130 | |
| Qwen3.5-0.8B (base) | 0.113 | 0.377 | 0.261 | 22/29 |

On real requests MARC is far below its synthetic score: the "96%" holds for MARC-eval-unseen, not for open-ended real
asks. Its main miss is picking a service when the poster's limits are not stated by any candidate. The key is itself
imperfect (some agreed labels are arguable) and 53 rows is small.

### No general regression

| | Qwen3.5-0.8B | MARC-0.8B |
|---|---:|---:|
| ARC-Challenge (1,172) | 0.620 | 0.667 |
| MMLU, 1,000-question samples, seeds 0 / 1 / 2 | 0.454 / 0.481 / 0.442 | 0.466 / 0.534 / 0.429 |

### Round 3 vs round 1

Round 3 is the release. It is better on most metrics and slightly worse on a few; every number is on the same rows and
seeds.

| | Round 1 | Round 3 |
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
| MARC-realworld (53 real asks) | 0.509 | 0.585 |

Bold marks the drops.

## Demo

The demo app (built in Lovable) runs only on real services: seven scenarios built from catalog entries with their
grounded evidence (listed prices, dated review scores with platform, status pages), each shown with its source links.
Nothing in the demo is invented. It calls MARC on Modal and shows the decision, the workflow graph, the rejected
candidates with reasons, and the benchmark tables above.

## Limits

- The eval comes from the same pipeline as the training data. Brands differ and nothing is duplicated, but a row was kept
  only when a blind grader agreed, which favours clear-cut cases.
- On real posted questions (MARC-realworld) it scores 0.585 exact match, below GPT-6.1-Terra (0.755); it picks a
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
| openai/gpt-6.1-terra | OpenRouter-served | baseline (120-row sample) |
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
| Hugging Face Jobs | every training run (1x H200), every eval and the open-weight baselines | $28.01 (1x H200 at $5/h; per-job in the run registry) |
| Hugging Face Hub | the model, both datasets, a private run bucket | |
| Baseten | scenario authoring and grading (DeepSeek-V4-Flash, gpt-oss-120b) | $28.53 |
| Nebius Token Factory | scenario authoring and grading (gpt-oss-120b, GLM-5.3-Flash), evidence extraction (Qwen3-30B-A3B), the Qwen3.8-27B baseline | $28.28 data + $2.61 baseline |
| Mistral | blind grading (Mistral Large 3) | $5.65 |
| Firecrawl | web evidence for 2,028 services (search) | 2,698 credits |
| White Circle | policy screen of all 15,772 released rows (harmful request, harmful help, planted-instruction following) | $0 billed |
| OpenRouter | GPT-6.1-Terra baseline, 120-row sample | $0.58 |
| Modal | the demo app's decision API (vLLM on an L4, scales to zero) | to be filled at launch |
| Lovable | the demo app | to be filled at launch |
| TypeSafe | the Jev baseline (not a partner track) | $0.18 |
